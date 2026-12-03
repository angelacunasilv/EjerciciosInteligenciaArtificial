"""
Video: desenfocar o cambiar el fondo.

MediaPipe Selfie Segmenter (IA) separa a la persona del fondo en cada cuadro.
Luego se combina: persona original + fondo desenfocado / imagen / color.

Para que sea rápido en CPU: el video se reduce a un lado máximo de 720 px y
se limita la duración (por defecto 20 s).
"""

import os
import subprocess

import cv2
import imageio_ffmpeg
import mediapipe as mp
import numpy as np

from .rutas import peso


def _segmentador():
    opciones = mp.tasks.vision.ImageSegmenterOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=peso("selfie_segmenter.tflite")),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_confidence_masks=True,
    )
    return mp.tasks.vision.ImageSegmenter.create_from_options(opciones)


def _preparar_fondo(modo, fondo_img, color, tam):
    w, h = tam
    if modo == "imagen" and fondo_img is not None:
        return cv2.resize(fondo_img[..., :3], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if modo == "color":
        return np.full((h, w, 3), color, np.float32)
    return None


def leer_cuadros(ruta, cada_segundos=1.0, max_cuadros=6):
    """Cuadros RGB repartidos a lo largo del video (para describirlo)."""
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(0, total - 1, min(max_cuadros, max(1, int(total / fps / cada_segundos))), dtype=int)
    cuadros = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            cuadros.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    return cuadros


def procesar_fondo(ruta_entrada, ruta_salida, modo="desenfocar", fondo_img=None,
                   color=(0, 177, 64), intensidad_blur=25, max_lado=720, max_segundos=20,
                   progreso=None):
    """modo: 'desenfocar' | 'imagen' | 'color'. Devuelve la ruta del MP4 resultante (H.264, con audio)."""
    cap = cv2.VideoCapture(ruta_entrada)
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = min(1.0, max_lado / max(w0, h0))
    w, h = int(w0 * f) // 2 * 2, int(h0 * f) // 2 * 2       # H.264 necesita medidas pares
    limite = min(total, int(fps * max_segundos))

    fondo_fijo = _preparar_fondo(modo, fondo_img, color, (w, h))
    k = intensidad_blur | 1                                  # tamaño impar

    # Se escribe con ffmpeg (H.264) para que el navegador lo pueda reproducir
    temporal = ruta_salida + ".sin_audio.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    escritor = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", temporal],
        stdin=subprocess.PIPE)

    mascara_prev = None
    with _segmentador() as seg:
        for i in range(limite):
            ok, cuadro = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(cuadro, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            res = seg.segment_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                        int(i * 1000 / fps))
            m = res.confidence_masks[0].numpy_view().astype(np.float32)
            if m.ndim == 3:
                m = m[..., 0]
            m = cv2.GaussianBlur(m, (0, 0), 3)               # bordes suaves
            if mascara_prev is not None:                     # evita parpadeo entre cuadros
                m = 0.6 * m + 0.4 * mascara_prev
            mascara_prev = m
            alfa = m[..., None]

            fondo = fondo_fijo if fondo_fijo is not None else \
                cv2.GaussianBlur(rgb, (k, k), 0).astype(np.float32)
            salida = (rgb * alfa + fondo * (1 - alfa)).clip(0, 255).astype(np.uint8)
            escritor.stdin.write(salida.tobytes())
            if progreso and i % 5 == 0:
                progreso((i + 1) / limite, f"Cuadro {i + 1}/{limite}")
    cap.release()
    escritor.stdin.close()
    escritor.wait()

    # Copia el audio original (si tiene) al video nuevo
    r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", temporal, "-i", ruta_entrada,
                        "-t", str(max_segundos), "-map", "0:v", "-map", "1:a?", "-c:v", "copy",
                        "-c:a", "aac", "-shortest", ruta_salida])
    if r.returncode != 0:
        os.replace(temporal, ruta_salida)
    else:
        os.remove(temporal)
    return ruta_salida
