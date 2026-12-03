"""
Descarga todos los modelos de IA que usa el Portarretrato Digital.

Se corre UNA vez (tarda varios minutos, son ~3 GB en total):
    ..\\..\\.venv\\Scripts\\python.exe descargar_modelos.py

Los pesos se guardan en la carpeta pesos/ (no se sube a GitHub).
"""

import os
import urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
PESOS = os.path.join(AQUI, "pesos")
HF_CACHE = os.path.join(PESOS, "hf")

# (archivo, url, descripción)
ARCHIVOS = [
    ("RealESRGAN_x4plus.pth",
     "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
     "Real-ESRGAN: super-resolución x4"),
    ("GFPGANv1.4.pth",
     "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
     "GFPGAN: restauración de caras"),
    ("face_detection_yunet_2023mar.onnx",
     "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "YuNet: detector de caras con 5 puntos (ojos, nariz, boca)"),
    ("siggraph17.pth",
     "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
     "Colorización (Zhang et al., SIGGRAPH 2017)"),
    ("animegan_face_paint_512_v2.pt",
     "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt",
     "AnimeGANv2: estilo anime (retratos)"),
    ("animegan_paprika.pt",
     "https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/paprika.pt",
     "AnimeGANv2: estilo anime (paisajes / escenas)"),
    ("selfie_segmenter.tflite",
     "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
     "MediaPipe: segmentación de persona (fondo de video)"),
]

# Modelos de Hugging Face (se descargan con transformers)
MODELOS_HF = [
    ("Salesforce/blip-image-captioning-base", "BLIP: describe imágenes (en inglés)"),
    ("Helsinki-NLP/opus-mt-en-es", "MarianMT: traduce inglés -> español"),
    ("facebook/mms-tts-spa", "MMS-TTS: voz en español (narración)"),
]


def progreso(nombre):
    ultimo = [-1]

    def hook(bloques, tam_bloque, total):
        if total > 0:
            pct = min(100, bloques * tam_bloque * 100 // total) // 10 * 10
            if pct != ultimo[0]:          # solo imprime cada 10%
                ultimo[0] = pct
                print(f"   {nombre}: {pct}%", flush=True)
    return hook


def main():
    os.makedirs(PESOS, exist_ok=True)

    print("== Pesos de modelos ==")
    for archivo, url, desc in ARCHIVOS:
        destino = os.path.join(PESOS, archivo)
        if os.path.exists(destino) and os.path.getsize(destino) > 0:
            print(f" ✓ {desc} (ya estaba)")
            continue
        print(f" ↓ {desc}")
        temporal = destino + ".parcial"
        urllib.request.urlretrieve(url, temporal, progreso(archivo))
        os.replace(temporal, destino)
        print(f"   {archivo}: {os.path.getsize(destino) / 1e6:.1f} MB")

    print("\n== Modelos de Hugging Face ==")
    from huggingface_hub import list_repo_files, snapshot_download
    for repo, desc in MODELOS_HF:
        print(f" ↓ {desc}  ({repo})")
        # Pesos: .safetensors si el repo lo tiene; si no, pytorch_model.bin (BLIP y MarianMT)
        archivos = list_repo_files(repo)
        pesos = "*.safetensors" if any(f.endswith(".safetensors") for f in archivos) else "pytorch_model.bin"
        snapshot_download(repo, cache_dir=HF_CACHE,
                          allow_patterns=["*.json", "*.txt", "*.spm", "*.model", pesos])

    print("\nListo. Todos los modelos están en:", PESOS)


if __name__ == "__main__":
    main()
