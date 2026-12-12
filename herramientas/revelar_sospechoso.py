"""M7 · Revela qué error tenía tu sospechoso y qué pruebas de referencia lo destapan.

Úsalo SOLO después de escribir tu diagnóstico (el error y la prueba que lo destapó) en el cuaderno:
    uv run herramientas/revelar_sospechoso.py
"""
import base64
import json
import re
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cargar import modulo  # noqa: E402

CARPETA = Path(__file__).resolve().parent.parent
SOSPECHOSO = CARPETA / "codigo" / "m7_sospechoso.py"
DESCRIPCION = {
    "a": "falta dividir por √d_k antes del softmax",
    "b": "softmax por columnas (dim=1 en el tensor [b, T, T])",
    "c": "masked_fill sin guion bajo y sin reasignar: la máscara no se aplica",
    "d": "máscara con diagonal=0: también tapa la diagonal",
    "f": "dropout antes del softmax (sobre las puntuaciones, no sobre los pesos)",
    "g": "máscara sin recortar a [:T, :T]: falla si entran menos tokens que context_length",
}


def main():
    if not SOSPECHOSO.exists():
        sys.exit("No hay sospechoso: ejecuta antes `uv run herramientas/sorteo_sospechoso.py`.")
    if sys.stdin.isatty():
        r = input("¿Has escrito ya en el cuaderno el error y la prueba que lo destapó? (s/n) ")
        if r.strip().lower() not in ("s", "si", "sí"):
            sys.exit("Escríbelo primero: la gracia del duelo es diagnosticar a ciegas.")
    sello = re.search(r'_SELLO = "([^"]+)"', SOSPECHOSO.read_text(encoding="utf-8")).group(1)
    letra = json.loads(zlib.decompress(base64.b85decode(sello)))["letra"]

    duelo = modulo("duelo")
    _, antes, despues = duelo.ERRORES[letra]
    print(f"\nEl error era ({letra}): {DESCRIPCION[letra]}")
    print("\nLínea original:")
    print("    " + antes.replace("\n", "\n    "))
    print("Línea con el error:")
    print("    " + despues.replace("\n", "\n    "))
    cls = duelo.con_error(letra)
    print("\nPruebas de referencia (✓ pasa · ✗ falla, es decir, lo destapa · ✗! RuntimeError):")
    for prueba in duelo.PRUEBAS:
        print(f"    {prueba.__name__[2:]:<24} {duelo.ejecutar(cls, prueba)}")
    print("\nCompara con tu diagnóstico y anota la corrección en el cuaderno. La tabla completa está "
          "en soluciones/M7.md.")


if __name__ == "__main__":
    main()
