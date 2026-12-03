"""Álbum del portarretrato: lista de elementos procesados guardada en resultados/album.json."""

import json
import os
import time

from .rutas import RESULTADOS

ARCHIVO = os.path.join(RESULTADOS, "album.json")


def cargar():
    if not os.path.exists(ARCHIVO):
        return []
    with open(ARCHIVO, encoding="utf-8") as f:
        album = json.load(f)
    # descarta elementos cuyos archivos ya no existen
    return [e for e in album if os.path.exists(e["resultado"])]


def guardar(album):
    with open(ARCHIVO, "w", encoding="utf-8") as f:
        json.dump(album, f, ensure_ascii=False, indent=2)


def agregar(elemento):
    album = cargar()
    elemento["id"] = time.strftime("%Y%m%d_%H%M%S")
    album.append(elemento)
    guardar(album)
    return album


def quitar(indice):
    album = cargar()
    if 0 <= indice < len(album):
        e = album.pop(indice)
        for clave in ("original", "resultado", "anime", "narracion"):
            ruta = e.get(clave)
            if ruta and os.path.exists(ruta) and os.path.dirname(ruta) == RESULTADOS:
                os.remove(ruta)
        guardar(album)
    return album


def nueva_ruta(prefijo, extension):
    return os.path.join(RESULTADOS, f"{prefijo}_{time.strftime('%Y%m%d_%H%M%S')}.{extension}")
