"""Rutas y configuración comunes."""

import os

import torch

PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PESOS = os.path.join(PROYECTO, "pesos")
HF_CACHE = os.path.join(PESOS, "hf")
RESULTADOS = os.path.join(PROYECTO, "resultados")
os.makedirs(RESULTADOS, exist_ok=True)

DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(max(1, os.cpu_count() or 1))


def peso(nombre):
    ruta = os.path.join(PESOS, nombre)
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"Falta {nombre}. Corre primero: python descargar_modelos.py")
    return ruta
