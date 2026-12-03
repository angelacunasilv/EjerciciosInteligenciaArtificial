"""
Mejora de fotos.

Orden del proceso (cada paso es opcional):
  1. Colorizar           -> SIGGRAPH17 (IA)          foto en blanco y negro -> color
  2. Super-resolución    -> Real-ESRGAN x4 (IA)      más resolución y nitidez
  3. Restaurar caras     -> YuNet (IA) + GFPGAN (IA) detecta cada cara y la reconstruye
  4. Ajustes             -> OpenCV                   brillo, contraste (CLAHE) y nitidez
  5. Estilo anime        -> AnimeGANv2 (IA)          versión anime de la foto mejorada

Todas las funciones reciben y devuelven imágenes RGB uint8 (numpy, alto x ancho x 3).
"""

import cv2
import numpy as np
import spandrel
import torch

from .arquitecturas import AnimeGenerator, SIGGRAPHGenerator
from .rutas import DISPOSITIVO, peso

_cache = {}   # los modelos se cargan una sola vez


def _modelo(nombre, cargar):
    if nombre not in _cache:
        _cache[nombre] = cargar()
    return _cache[nombre]


def _a_tensor(rgb):
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DISPOSITIVO)


def _a_imagen(t):
    return (t.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy())


def es_blanco_y_negro(rgb, umbral=12.0):
    """True si la foto casi no tiene color: blanco y negro o sepia.
    Se suaviza primero para que el ruido no cuente como color y se mide la
    saturación (croma) en el espacio Lab."""
    suave = cv2.GaussianBlur(rgb, (0, 0), 3)
    lab = cv2.cvtColor(suave, cv2.COLOR_RGB2LAB).astype(np.float32)
    croma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    # sepia = tono parejo: se descuenta el tinte promedio y se mide cuánto varía el color
    tinte = np.hypot(lab[..., 1] - lab[..., 1].mean(), lab[..., 2] - lab[..., 2].mean())
    return float(np.percentile(croma, 90)) < umbral or float(np.percentile(tinte, 90)) < umbral * 0.5


# ----------------------------------------------------------------------
# 1. Colorizar
# ----------------------------------------------------------------------
def _cargar_colorizador():
    red = SIGGRAPHGenerator()
    red.load_state_dict(torch.load(peso("siggraph17.pth"), map_location="cpu", weights_only=True))
    return red.eval().to(DISPOSITIVO)


@torch.inference_mode()
def colorizar(rgb):
    """La red ve la luminosidad (L) a 256x256 y predice el color (a, b).
    El color se amplía al tamaño original y se combina con la L original (conserva detalle)."""
    red = _modelo("colorizar", _cargar_colorizador)
    gris = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    lab = cv2.cvtColor(gris.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    l_256 = cv2.resize(lab[..., 0], (256, 256), interpolation=cv2.INTER_AREA)
    ab = red(torch.from_numpy(l_256)[None, None].to(DISPOSITIVO))[0].permute(1, 2, 0).cpu().numpy()
    ab = cv2.resize(ab, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    resultado = cv2.cvtColor(np.dstack([lab[..., 0], ab]), cv2.COLOR_Lab2RGB)
    return (resultado.clip(0, 1) * 255).round().astype(np.uint8)


# ----------------------------------------------------------------------
# 2. Super-resolución
# ----------------------------------------------------------------------
@torch.inference_mode()
def super_resolucion(rgb, escala=4, max_lado_entrada=720, mosaico=256, progreso=None):
    """Real-ESRGAN x4 por mosaicos (para no agotar la memoria).
    escala=2 hace x4 y luego reduce a la mitad (queda más nítido que un x2 directo)."""
    modelo = _modelo("esrgan", lambda: spandrel.ModelLoader().load_from_file(
        peso("RealESRGAN_x4plus.pth")).to(DISPOSITIVO).eval())

    h, w = rgb.shape[:2]
    if max(h, w) > max_lado_entrada:                      # limita el tiempo en CPU
        f = max_lado_entrada / max(h, w)
        rgb = cv2.resize(rgb, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]

    entrada = _a_tensor(rgb)
    salida = torch.zeros(1, 3, h * 4, w * 4)
    margen = 16
    pasos = [(y, x) for y in range(0, h, mosaico) for x in range(0, w, mosaico)]
    for i, (y, x) in enumerate(pasos):
        y0, x0 = max(y - margen, 0), max(x - margen, 0)
        y1, x1 = min(y + mosaico + margen, h), min(x + mosaico + margen, w)
        sr = modelo(entrada[:, :, y0:y1, x0:x1]).cpu()
        ty, tx = (y - y0) * 4, (x - x0) * 4
        alto, ancho = (min(y + mosaico, h) - y) * 4, (min(x + mosaico, w) - x) * 4
        salida[:, :, y * 4:y * 4 + alto, x * 4:x * 4 + ancho] = sr[:, :, ty:ty + alto, tx:tx + ancho]
        if progreso:
            progreso((i + 1) / len(pasos), "Super-resolución")

    resultado = _a_imagen(salida)
    if escala == 2:
        resultado = cv2.resize(resultado, (w * 2, h * 2), interpolation=cv2.INTER_AREA)
    return resultado


# ----------------------------------------------------------------------
# 3. Restaurar caras
# ----------------------------------------------------------------------
# Posición estándar de ojos, nariz y comisuras de la boca en una cara de 512x512 (FFHQ)
_PLANTILLA_512 = np.array([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02],
                           [201.26, 371.41], [313.09, 371.15]], dtype=np.float32)


def detectar_caras(rgb, confianza=0.6):
    """YuNet: devuelve una lista de 5 puntos (ojo izq, ojo der, nariz, boca izq, boca der)."""
    h, w = rgb.shape[:2]
    detector = cv2.FaceDetectorYN.create(peso("face_detection_yunet_2023mar.onnx"), "", (w, h),
                                         score_threshold=confianza)
    _, caras = detector.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    puntos = []
    for c in (caras if caras is not None else []):
        p = c[4:14].reshape(5, 2)
        ojos = p[:2][np.argsort(p[:2, 0])]                # izquierda -> derecha en la imagen
        boca = p[3:5][np.argsort(p[3:5, 0])]
        puntos.append(np.vstack([ojos, p[2:3], boca]).astype(np.float32))
    return puntos


@torch.inference_mode()
def restaurar_caras(rgb, intensidad=0.8):
    """Alinea cada cara a 512x512, la reconstruye con GFPGAN y la pega de vuelta con bordes suaves.
    intensidad: 0 = cara original, 1 = cara 100% restaurada."""
    gfpgan = _modelo("gfpgan", lambda: spandrel.ModelLoader().load_from_file(
        peso("GFPGANv1.4.pth")).to(DISPOSITIVO).eval())
    puntos_caras = detectar_caras(rgb)
    if not puntos_caras:
        return rgb, 0

    h, w = rgb.shape[:2]
    resultado = rgb.astype(np.float32)
    mascara_base = np.zeros((512, 512), np.float32)
    cv2.rectangle(mascara_base, (24, 24), (488, 488), 1.0, -1)
    mascara_base = cv2.GaussianBlur(mascara_base, (0, 0), 16)

    for puntos in puntos_caras:
        matriz, _ = cv2.estimateAffinePartial2D(puntos, _PLANTILLA_512, method=cv2.LMEDS)
        if matriz is None:
            continue
        cara = cv2.warpAffine(rgb, matriz, (512, 512), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)
        x = _a_tensor(cara) * 2 - 1                       # GFPGAN trabaja en rango [-1, 1]
        restaurada = ((gfpgan.model(x)[0] + 1) / 2)
        restaurada = _a_imagen(restaurada).astype(np.float32)

        inversa = cv2.invertAffineTransform(matriz)
        cara_vuelta = cv2.warpAffine(restaurada, inversa, (w, h), flags=cv2.INTER_LINEAR)
        mascara = cv2.warpAffine(mascara_base, inversa, (w, h))[..., None] * intensidad
        resultado = resultado * (1 - mascara) + cara_vuelta * mascara

    return resultado.clip(0, 255).astype(np.uint8), len(puntos_caras)


# ----------------------------------------------------------------------
# 4. Brillo, contraste y nitidez (procesamiento clásico)
# ----------------------------------------------------------------------
def ajustar(rgb, brillo=0, contraste=0, nitidez=0):
    """brillo: -50..50 | contraste: 0..10 (CLAHE, realza detalles locales) | nitidez: 0..2"""
    img = rgb
    if contraste > 0:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=1.0 + contraste * 0.3, tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if brillo != 0:
        gamma = 1.0 - brillo / 100.0                      # gamma < 1 aclara, > 1 oscurece
        tabla = (np.linspace(0, 1, 256) ** gamma * 255).clip(0, 255).astype(np.uint8)
        img = cv2.LUT(img, tabla)
    if nitidez > 0:
        desenfocada = cv2.GaussianBlur(img, (0, 0), 2.0)
        img = cv2.addWeighted(img, 1 + nitidez, desenfocada, -nitidez, 0)   # máscara de enfoque
    return img


# ----------------------------------------------------------------------
# 5. Estilo anime
# ----------------------------------------------------------------------
def _cargar_anime(archivo):
    red = AnimeGenerator()
    red.load_state_dict(torch.load(peso(archivo), map_location="cpu", weights_only=True))
    return red.eval().to(DISPOSITIVO)


@torch.inference_mode()
def anime(rgb, estilo="retrato", max_lado=1024):
    archivo = "animegan_face_paint_512_v2.pt" if estilo == "retrato" else "animegan_paprika.pt"
    red = _modelo(f"anime_{estilo}", lambda: _cargar_anime(archivo))
    h, w = rgb.shape[:2]
    f = min(1.0, max_lado / max(h, w))
    nh, nw = int(h * f) // 4 * 4, int(w * f) // 4 * 4     # múltiplos de 4 para la red
    pequena = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    salida = red(_a_tensor(pequena) * 2 - 1)
    return _a_imagen((salida + 1) / 2)


# ----------------------------------------------------------------------
# Proceso completo
# ----------------------------------------------------------------------
def mejorar_foto(rgb, colorear=False, escala=4, caras=True, intensidad_caras=0.8,
                 brillo=0, contraste=0, nitidez=0, estilo_anime=None, progreso=None):
    """Aplica los pasos elegidos. Devuelve (imagen_mejorada, imagen_anime_o_None, pasos_hechos)."""
    def avisar(p, texto):
        if progreso:
            progreso(p, texto)

    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    rgb = rgb[..., :3]
    pasos = []

    if colorear:
        avisar(0.05, "Colorizando")
        rgb = colorizar(rgb)
        pasos.append("colorizada (SIGGRAPH17)")
    if escala in (2, 4):
        rgb = super_resolucion(rgb, escala, progreso=lambda p, t: avisar(0.1 + 0.6 * p, t))
        pasos.append(f"resolución x{escala} (Real-ESRGAN)")
    if caras:
        avisar(0.75, "Restaurando caras")
        rgb, n = restaurar_caras(rgb, intensidad_caras)
        pasos.append(f"{n} cara(s) restaurada(s) (YuNet + GFPGAN)" if n else "sin caras detectadas")
    if brillo or contraste or nitidez:
        rgb = ajustar(rgb, brillo, contraste, nitidez)
        pasos.append("brillo/contraste/nitidez")
    version_anime = None
    if estilo_anime:
        avisar(0.9, "Estilo anime")
        version_anime = anime(rgb, estilo_anime)
        pasos.append(f"versión anime '{estilo_anime}' (AnimeGANv2)")
    avisar(1.0, "Listo")
    return rgb, version_anime, pasos
