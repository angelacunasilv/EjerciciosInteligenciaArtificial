"""
Describir y narrar en español.

  BLIP (IA)       imagen -> descripción en inglés
  MarianMT (IA)   inglés -> español
  MMS-TTS (IA)    texto en español -> voz (archivo WAV)
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")   # los modelos ya están descargados en pesos/hf
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import scipy.io.wavfile
import torch
from transformers import (BlipForConditionalGeneration, BlipProcessor, MarianMTModel,
                          MarianTokenizer, VitsModel, AutoTokenizer)

from .rutas import DISPOSITIVO, HF_CACHE

_cache = {}


def _cargar(nombre):
    if nombre in _cache:
        return _cache[nombre]
    if nombre == "blip":
        repo = "Salesforce/blip-image-captioning-base"
        m = (BlipProcessor.from_pretrained(repo, cache_dir=HF_CACHE),
             BlipForConditionalGeneration.from_pretrained(repo, cache_dir=HF_CACHE).to(DISPOSITIVO).eval())
    elif nombre == "traductor":
        repo = "Helsinki-NLP/opus-mt-en-es"
        m = (MarianTokenizer.from_pretrained(repo, cache_dir=HF_CACHE),
             MarianMTModel.from_pretrained(repo, cache_dir=HF_CACHE).to(DISPOSITIVO).eval())
    else:
        repo = "facebook/mms-tts-spa"
        m = (AutoTokenizer.from_pretrained(repo, cache_dir=HF_CACHE),
             VitsModel.from_pretrained(repo, cache_dir=HF_CACHE).to(DISPOSITIVO).eval())
    _cache[nombre] = m
    return m


@torch.inference_mode()
def describir_en_ingles(imagenes_rgb, inicio="a photograph of"):
    """Una descripción por imagen. 'inicio' guía a BLIP para frases más completas."""
    proc, modelo = _cargar("blip")
    entrada = proc(images=list(imagenes_rgb), text=[inicio] * len(imagenes_rgb),
                   return_tensors="pt").to(DISPOSITIVO)
    salida = modelo.generate(**entrada, max_new_tokens=40, num_beams=3, repetition_penalty=1.3)
    return [proc.decode(s, skip_special_tokens=True).strip() for s in salida]


@torch.inference_mode()
def traducir(textos):
    tok, modelo = _cargar("traductor")
    entrada = tok(list(textos), return_tensors="pt", padding=True).to(DISPOSITIVO)
    salida = modelo.generate(**entrada, max_new_tokens=80, max_length=None, num_beams=4)
    return [tok.decode(s, skip_special_tokens=True) for s in salida]


def _frase(texto):
    texto = texto.strip().rstrip(".")
    return texto[:1].upper() + texto[1:] + "." if texto else ""


def describir_foto(rgb):
    """Descripción breve en español de una foto."""
    ingles = describir_en_ingles([rgb])[0]
    return _frase(traducir([ingles])[0]), ingles


def describir_video(cuadros):
    """Describe varios momentos del video y arma una narración corta sin frases repetidas."""
    if not cuadros:
        return "No se pudieron leer cuadros del video.", []
    ingles = describir_en_ingles(cuadros, inicio="a video frame of")
    # quita la frase guía para que la narración no diga "un fotograma de video de..."
    ingles = [t.replace("a video frame of", "").replace("a video of", "").replace(" ' s", "'s").strip()
              for t in ingles]
    unicas = []
    for frase in ingles:                       # quita descripciones casi iguales
        palabras = set(frase.split())
        if all(len(palabras & set(u.split())) / max(len(palabras), 1) < 0.7 for u in unicas):
            unicas.append(frase)
    espanol = [_frase(t) for t in traducir(unicas)][:5]
    conectores = ["Al inicio se ve", "Después aparece", "Más adelante se ve", "Luego aparece"]
    partes = []
    for i, frase in enumerate(espanol):
        cuerpo = frase[:1].lower() + frase[1:]
        if len(espanol) == 1:
            partes.append(f"En el video se ve {cuerpo}")
        elif i == len(espanol) - 1:
            partes.append(f"Al final se ve {cuerpo}")
        else:
            partes.append(f"{conectores[min(i, 3)]} {cuerpo}")
    return " ".join(partes), unicas


@torch.inference_mode()
def narrar(texto, ruta_wav):
    """Convierte el texto en voz (español) y lo guarda como WAV."""
    tok, modelo = _cargar("voz")
    entrada = tok(texto, return_tensors="pt").to(DISPOSITIVO)
    torch.manual_seed(0)                       # misma voz cada vez
    audio = modelo(**entrada).waveform[0].cpu().numpy()
    audio = (audio / max(np.abs(audio).max(), 1e-6) * 0.9 * 32767).astype(np.int16)
    scipy.io.wavfile.write(ruta_wav, modelo.config.sampling_rate, audio)
    return ruta_wav
