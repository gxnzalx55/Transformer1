"""M7 · Duelo de sabotaje: crea una CausalAttention «sospechosa» con UN error escondido.

Uso, desde la carpeta Agente-Tutor-Humano:
    uv run herramientas/sorteo_sospechoso.py            # sorteo normal
    uv run herramientas/sorteo_sospechoso.py --otra     # otro sorteo (si ya resolviste el primero)

Escribe `codigo/m7_sospechoso.py`. **No lo abras**: impórtalo y pruébalo desde tus pruebas
(`from m7_sospechoso import CausalAttention as Sospechosa`). El código va comprimido para que no
se lea de un vistazo; desofuscarlo es como mirar las soluciones antes de tiempo.
Cuando hayas escrito tu diagnóstico, `uv run herramientas/revelar_sospechoso.py` te dice cuál era.
"""
import argparse
import base64
import json
import random
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cargar import modulo  # noqa: E402

CARPETA = Path(__file__).resolve().parent.parent
DESTINO = CARPETA / "codigo" / "m7_sospechoso.py"
SORTEO = ["a", "f", "g"]                 # errores que no se ven a simple vista
OTROS = ["b", "c", "d"]                  # con --otra, si ya has resuelto uno

PLANTILLA = '''"""M7 · Sospechoso. NO LO LEAS: impórtalo y pruébalo.

    from m7_sospechoso import CausalAttention as Sospechosa

Generado por herramientas/sorteo_sospechoso.py. Mismas firmas que tu CausalAttention.
"""
import base64 as _b
import zlib as _z

import torch
import torch.nn as nn

_SELLO = "{sello}"
exec(_z.decompress(_b.b85decode("{codigo}")).decode("utf-8"))
'''


def _ocultar(texto):
    return base64.b85encode(zlib.compress(texto.encode("utf-8"), 9)).decode("ascii")


def crear(letra, destino=DESTINO):
    duelo = modulo("duelo")
    _, antes, despues = duelo.ERRORES[letra]
    codigo = duelo.ORIGINAL.replace(antes, despues)
    sello = _ocultar(json.dumps({"letra": letra}))
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(PLANTILLA.format(sello=sello, codigo=_ocultar(codigo)), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--otra", action="store_true", help="sortear entre otros errores")
    args = p.parse_args()

    crear(random.choice(SORTEO + OTROS if args.otra else SORTEO))
    print(f"Sospechoso creado en {DESTINO.relative_to(CARPETA)}.")
    print("No lo abras. Impórtalo en tus pruebas:")
    print("    from m7_sospechoso import CausalAttention as Sospechosa")


if __name__ == "__main__":
    main()
