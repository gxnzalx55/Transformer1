"""Carga el código de referencia que usan las herramientas (comprobar_entorno, sorteo, revelar).

Va comprimido en `_datos.txt` para que no lo leas por accidente: incluye la lista de errores del
duelo de M7. No es un secreto: es como abrir las soluciones antes de tiempo.
"""
import base64
import json
import sys
import types
import zlib
from pathlib import Path

_DATOS = Path(__file__).with_name("_datos.txt")


def _fuentes():
    return json.loads(zlib.decompress(base64.b85decode(_DATOS.read_text().strip())).decode("utf-8"))


def modulo(nombre):
    """Devuelve el módulo de referencia `nombre` ('atencion' o 'duelo')."""
    clave = f"_ref_{nombre}"
    if clave in sys.modules:
        return sys.modules[clave]
    if nombre == "duelo":
        sys.modules["atencion"] = modulo("atencion")   # el duelo hace `import atencion`
    m = types.ModuleType(clave)
    sys.modules[clave] = m
    exec(compile(_fuentes()[nombre], f"<referencia {nombre}>", "exec"), m.__dict__)
    return m


def empaquetar(fuentes):
    """Solo para producción: dict nombre -> código fuente  ->  texto de `_datos.txt`."""
    return base64.b85encode(zlib.compress(json.dumps(fuentes).encode("utf-8"), 9)).decode("ascii")
