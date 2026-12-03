"""
Proyecto Final - Portarretrato Digital con IA (Gradio)

Modelos de IA usados:
  Fotos:  SIGGRAPH17 (colorizar), Real-ESRGAN (resolución), YuNet + GFPGAN (caras),
          AnimeGANv2 (estilo anime)
  Video:  MediaPipe Selfie Segmenter (separar persona del fondo)
  Texto:  BLIP (describir imagen), MarianMT (inglés -> español), MMS-TTS (voz en español)

Ejecutar desde esta carpeta:
    ..\\..\\.venv\\Scripts\\python.exe app.py
y abrir http://127.0.0.1:7860
"""

import os
import shutil
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import gradio as gr
import numpy as np

from ia import album, descripcion, fotos, video
from ia.rutas import RESULTADOS

SEGUNDOS_FOTO = 8


def guardar_imagen(rgb, prefijo):
    ruta = album.nueva_ruta(prefijo, "jpg")
    cv2.imwrite(ruta, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return ruta


def duracion_video(ruta):
    cap = cv2.VideoCapture(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps if fps else 0


# ======================================================================
# Pestaña FOTOS
# ======================================================================
def revisar_foto(img):
    if img is None:
        return gr.update(), ""
    bn = fotos.es_blanco_y_negro(img)
    h, w = img.shape[:2]
    info = f"{w}×{h} px · " + ("parece **blanco y negro / sepia** → se recomienda colorizar" if bn
                               else "foto a color")
    return gr.update(value=bn), info


def procesar_foto(img, colorear, escala, caras, intensidad, brillo, contraste, nitidez,
                  anime, estilo, describir, progress=gr.Progress()):
    if img is None:
        raise gr.Error("Primero sube una foto.")
    escala = {"Sin cambio": 1, "×2": 2, "×4": 4}[escala]
    mejorada, version_anime, pasos = fotos.mejorar_foto(
        img, colorear=colorear, escala=escala, caras=caras, intensidad_caras=intensidad,
        brillo=brillo, contraste=contraste, nitidez=nitidez,
        estilo_anime=("retrato" if estilo == "Retrato" else "paisaje") if anime else None,
        progreso=lambda p, t: progress(p, desc=t))

    texto = ""
    if describir:
        progress(0.95, desc="Describiendo la foto")
        texto, _ = descripcion.describir_foto(mejorada)

    elemento = {"tipo": "foto", "original": guardar_imagen(img, "foto_original"),
                "resultado": guardar_imagen(mejorada, "foto_mejorada"),
                "anime": guardar_imagen(version_anime, "foto_anime") if version_anime is not None else None,
                "descripcion": texto, "pasos": pasos}
    album.agregar(elemento)

    antes = cv2.resize(img[..., :3], (mejorada.shape[1], mejorada.shape[0]), interpolation=cv2.INTER_CUBIC)
    resumen = "**Pasos aplicados:** " + ", ".join(pasos) + (f"\n\n**Descripción:** {texto}" if texto else "")
    return (antes, mejorada), version_anime, resumen + "\n\n✅ Agregada al portarretrato.", tabla_album()


# ======================================================================
# Pestaña VIDEOS
# ======================================================================
def procesar_video(ruta, modo, fondo_img, color, intensidad, describir, narrar_audio,
                   progress=gr.Progress()):
    if not ruta:
        raise gr.Error("Primero sube un video.")
    modo = {"Desenfocar fondo": "desenfocar", "Cambiar fondo por imagen": "imagen",
            "Cambiar fondo por color": "color"}[modo]
    if modo == "imagen" and fondo_img is None:
        raise gr.Error("Sube la imagen que quieres de fondo.")
    rgb_color = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if color.startswith("#") else (0, 177, 64)

    original = album.nueva_ruta("video_original", os.path.splitext(ruta)[1].lstrip(".") or "mp4")
    shutil.copy(ruta, original)
    salida = album.nueva_ruta("video_fondo", "mp4")
    video.procesar_fondo(original, salida, modo=modo, fondo_img=fondo_img, color=rgb_color,
                         intensidad_blur=int(intensidad),
                         progreso=lambda p, t: progress(0.85 * p, desc=t))

    texto, wav = "", None
    if describir:
        progress(0.88, desc="Describiendo el video")
        texto, _ = descripcion.describir_video(video.leer_cuadros(salida))
        if narrar_audio:
            progress(0.95, desc="Generando narración")
            wav = descripcion.narrar(texto, album.nueva_ruta("narracion", "wav"))

    album.agregar({"tipo": "video", "original": original, "resultado": salida, "anime": None,
                   "descripcion": texto, "narracion": wav, "pasos": [f"fondo: {modo} (MediaPipe)"]})
    return salida, texto, wav, "✅ Agregado al portarretrato.", tabla_album()


# ======================================================================
# Álbum y portarretrato
# ======================================================================
def tabla_album():
    filas = []
    for i, e in enumerate(album.cargar()):
        filas.append([i, "🖼️ Foto" if e["tipo"] == "foto" else "🎬 Video",
                      ", ".join(e.get("pasos", [])), e.get("descripcion", "")])
    return filas


def lista_diapositivas():
    """Cada foto aparece mejorada y, si tiene, también en su versión anime."""
    diapositivas = []
    for e in album.cargar():
        if e["tipo"] == "foto":
            diapositivas.append(("foto", e["resultado"], e.get("descripcion", ""), None))
            if e.get("anime"):
                diapositivas.append(("foto", e["anime"], "Versión estilo anime. " + e.get("descripcion", ""), None))
        else:
            diapositivas.append(("video", e["resultado"], e.get("descripcion", ""), e.get("narracion")))
    return diapositivas


def mostrar(indice):
    lista = lista_diapositivas()
    if not lista:
        return (gr.update(visible=True, value=None), gr.update(visible=False, value=None),
                "### Aún no hay elementos. Procesa fotos o videos primero.", None, 0, gr.update())
    indice %= len(lista)
    tipo, ruta, texto, wav = lista[indice]
    segundos = SEGUNDOS_FOTO if tipo == "foto" else max(SEGUNDOS_FOTO, duracion_video(ruta) + 1)
    pie = f"### {texto}\n<small>{indice + 1} de {len(lista)}</small>" if texto else f"<small>{indice + 1} de {len(lista)}</small>"
    return (gr.update(visible=tipo == "foto", value=ruta if tipo == "foto" else None),
            gr.update(visible=tipo == "video", value=ruta if tipo == "video" else None),
            pie, wav, indice, gr.Timer(value=segundos))


def siguiente(indice):
    return mostrar(indice + 1)


def anterior(indice):
    return mostrar(indice - 1)


def eliminar(indice):
    album.quitar(int(indice))
    return tabla_album()


# ======================================================================
# Interfaz
# ======================================================================
CSS = """
#marco { border: 18px solid #5b3a1e; border-radius: 10px; box-shadow: 0 8px 25px rgba(0,0,0,.45);
         background: #111; padding: 6px; }
#pie { text-align: center; }
"""

with gr.Blocks(title="Portarretrato Digital IA") as demo:
    gr.Markdown("# 🖼️ Portarretrato Digital con IA\nMejora fotos y videos con varios modelos de IA "
                "y muéstralos de forma rotativa.")

    with gr.Tab("🎞️ Portarretrato"):
        indice = gr.State(0)
        with gr.Column(elem_id="marco"):
            vista_foto = gr.Image(show_label=False, height=520, interactive=False, buttons=[])
            vista_video = gr.Video(show_label=False, height=520, autoplay=True, loop=True,
                                   interactive=False, visible=False)
        pie = gr.Markdown(elem_id="pie")
        narracion = gr.Audio(label="Narración", autoplay=True, interactive=False)
        with gr.Row():
            b_ant = gr.Button("⏮️ Anterior")
            b_play = gr.Button("▶️ Iniciar rotación", variant="primary")
            b_pausa = gr.Button("⏸️ Pausar")
            b_sig = gr.Button("Siguiente ⏭️")
        reloj = gr.Timer(value=SEGUNDOS_FOTO, active=False)

        salidas = [vista_foto, vista_video, pie, narracion, indice, reloj]
        reloj.tick(siguiente, indice, salidas)
        b_sig.click(siguiente, indice, salidas)
        b_ant.click(anterior, indice, salidas)
        b_play.click(lambda i: mostrar(i)[:5] + (gr.Timer(active=True),), indice, salidas)
        b_pausa.click(lambda: gr.Timer(active=False), None, reloj)

    with gr.Tab("📷 Fotos"):
        with gr.Row():
            with gr.Column():
                f_entrada = gr.Image(label="Foto", type="numpy", height=320)
                f_info = gr.Markdown()
                f_color = gr.Checkbox(label="🎨 Colorizar (fotos en blanco y negro / sepia)")
                f_escala = gr.Radio(["Sin cambio", "×2", "×4"], value="×2", label="🔍 Aumentar resolución (Real-ESRGAN)")
                with gr.Row():
                    f_caras = gr.Checkbox(value=True, label="🙂 Restaurar caras (GFPGAN)")
                    f_int = gr.Slider(0, 1, 0.8, step=0.1, label="Intensidad de restauración")
                f_brillo = gr.Slider(-40, 40, 0, step=5, label="☀️ Brillo")
                f_contraste = gr.Slider(0, 10, 3, step=1, label="◐ Contraste / realce de detalles")
                f_nitidez = gr.Slider(0, 2, 0.3, step=0.1, label="✨ Nitidez")
                with gr.Row():
                    f_anime = gr.Checkbox(label="🌸 Crear versión anime (AnimeGANv2)")
                    f_estilo = gr.Radio(["Retrato", "Paisaje"], value="Retrato", label="Estilo anime")
                f_desc = gr.Checkbox(value=True, label="📝 Describir en español (BLIP + traducción)")
                f_boton = gr.Button("Mejorar y agregar al portarretrato", variant="primary")
            with gr.Column():
                f_slider = gr.ImageSlider(label="Antes / después (arrastra la barra)", height=420)
                f_anime_out = gr.Image(label="Versión anime", height=300, interactive=False)
                f_resumen = gr.Markdown()

    with gr.Tab("🎬 Videos"):
        with gr.Row():
            with gr.Column():
                v_entrada = gr.Video(label="Video (se procesan máximo 20 s)", height=320)
                v_modo = gr.Radio(["Desenfocar fondo", "Cambiar fondo por imagen", "Cambiar fondo por color"],
                                  value="Desenfocar fondo", label="Fondo (MediaPipe)")
                v_int = gr.Slider(5, 61, 25, step=2, label="Intensidad del desenfoque")
                v_fondo = gr.Image(label="Imagen de fondo", type="numpy", height=200, visible=False)
                v_colorp = gr.ColorPicker(value="#00b140", label="Color de fondo", visible=False)
                v_desc = gr.Checkbox(value=True, label="📝 Describir en español")
                v_narrar = gr.Checkbox(value=True, label="🔊 Narrar la descripción (voz en español)")
                v_boton = gr.Button("Procesar y agregar al portarretrato", variant="primary")
            with gr.Column():
                v_salida = gr.Video(label="Resultado", height=360, interactive=False)
                v_texto = gr.Markdown()
                v_audio = gr.Audio(label="Narración", interactive=False)
                v_estado = gr.Markdown()

    with gr.Tab("🗂️ Álbum"):
        a_tabla = gr.Dataframe(headers=["#", "Tipo", "Proceso", "Descripción"], value=tabla_album,
                               interactive=False, wrap=True)
        with gr.Row():
            a_num = gr.Number(label="# a eliminar", precision=0, value=0)
            a_borrar = gr.Button("🗑️ Eliminar", variant="stop")
            a_refrescar = gr.Button("🔄 Actualizar")

    # --- eventos ---
    f_entrada.upload(revisar_foto, f_entrada, [f_color, f_info])
    f_boton.click(procesar_foto,
                  [f_entrada, f_color, f_escala, f_caras, f_int, f_brillo, f_contraste, f_nitidez,
                   f_anime, f_estilo, f_desc],
                  [f_slider, f_anime_out, f_resumen, a_tabla])

    v_modo.change(lambda m: (gr.update(visible=m == "Cambiar fondo por imagen"),
                             gr.update(visible=m == "Cambiar fondo por color"),
                             gr.update(visible=m == "Desenfocar fondo")),
                  v_modo, [v_fondo, v_colorp, v_int])
    v_boton.click(procesar_video, [v_entrada, v_modo, v_fondo, v_colorp, v_int, v_desc, v_narrar],
                  [v_salida, v_texto, v_audio, v_estado, a_tabla])

    a_borrar.click(eliminar, a_num, a_tabla)
    a_refrescar.click(tabla_album, None, a_tabla)
    demo.load(mostrar, indice, salidas)


if __name__ == "__main__":
    demo.launch(inbrowser=True, allowed_paths=[RESULTADOS], css=CSS)
