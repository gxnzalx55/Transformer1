# Unidad 5 — Mecanismos de atención (M1–M9)

Actividad para trabajar el capítulo 3 de Raschka, *Build a Large Language Model (From
Scratch)*, §3.3–§3.6, y una misión extra con GPT-2 real.

Basada en las fichas de `misiones/`, que te proporcionan el código en bloques pequeños, te piden que **predigas
antes de ejecutar** y te hacen explicar lo que ocurre.

## 1. Qué hay en la carpeta

| Ruta                                                                  | Para qué sirve                                                                                       |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `LEEME.md`                                                          | esta guía                                                                                            |
| `misiones/M1.md` … `M9.md`                                       | una ficha por misión: bloques de código, predicciones, «explica esta línea», pregunta de control |
| `CUADERNO.md`                                                       | tu registro: predicciones, resultados, sorpresas y explicaciones. **Lo rellenas tú.**          |
| `soluciones/M1.md` … `M9.md`                                     | salidas esperadas y respuestas comentadas. **Ábrelas solo al terminar cada misión.**          |
| `codigo/`                                                           | aquí escribes tu módulo `atencion.py` y los scripts `m1_…py` … `m9_…py`                    |
| `herramientas/comprobar_entorno.py`                                 | comprueba que tu entorno reproduce M1–M9; solo dice OK / FALLO / OMITIDO                             |
| `herramientas/sorteo_sospechoso.py`, `revelar_sospechoso.py`      | el duelo de sabotaje de M7                                                                            |
| `pyproject.toml`, `.python-version`, `uv.lock`, `pylock.toml` | el entorno bloqueado (`uv sync --frozen`)                                                           |
| `entornos/macos-intel/`                                             | el entorno alternativo para Mac con procesador Intel                                                  |

La presentación de la unidad (`BLLM-Unidad5-Agent-Edition.pptx`) y la de clase
(`BLLM-Unit5_with-code.pptx`) están en la raíz del repo. Ten a mano también tu ejemplar del libro.

## 2. Preparación

El entorno se gestiona con **[uv](https://docs.astral.sh/uv/)** y está bloqueado en las versiones de
la ejecución de referencia. Hace falta internet para las primeras descargas (≈ 1 GB la primera vez).
No hace falta GPU; basta con 2 GB de RAM libres y ≈ 2,5 GB de disco (contando GPT-2).

**1. Instala uv** (una vez por ordenador)

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Crea el entorno** (dentro de esta carpeta; uv descarga Python si no lo tienes)

| Tu ordenador                                           | Comando                                             | Después, ejecuta así                                       |
| ------------------------------------------------------ | --------------------------------------------------- | ------------------------------------------------------------ |
| Windows x64, Mac con Apple Silicon (M1–M4), Linux x64 | `uv sync --frozen`                                | `uv run codigo/<script>.py`                                |
| **Mac con procesador Intel**                     | `uv sync --frozen --project entornos/macos-intel` | `uv run --project entornos/macos-intel codigo/<script>.py` |

¿No sabes qué Mac tienes? En el Terminal, `uname -m` da `arm64` (Apple Silicon) o `x86_64` (Intel).
En un Mac Intel el primer comando falla porque `torch 2.15` no existe para esa plataforma; el entorno
alternativo usa Python 3.12 y `torch 2.2.2`, la última versión para Mac Intel. Los resultados son los
mismos salvo dos detalles que las soluciones explican (el patrón del dropout en M6 y la sexta cifra
decimal en M9). En el resto de esta guía, si tienes Mac Intel, añade `--project entornos/macos-intel`
detrás de `uv run`.

**3. Comprueba el entorno**

```bash
uv run herramientas/comprobar_entorno.py
```

Deberías ver `OK` en M1–M8; M9 dice `OMITIDO` hasta que descargues GPT-2 (lo hace el bloque 1 de M9).
El script usa su propia copia del código, nunca imprime los números esperados y no te destripa las
misiones.

**4. GPT-2 para M9 (548 MB).** No hace falta ahora. Se descarga solo la primera vez que ejecutes el
bloque 1 de M9 y se guarda en `~/.cache/huggingface`. Si vas a trabajar sin buena conexión, ejecuta
antes ese bloque en casa.

## 3. Cómo se trabaja cada misión

Repite este ciclo con **cada bloque** de la ficha:

1. **Lee el bloque** y escríbelo (o cópialo) en el fichero que indica «**Va en:**». En un script
   de misión, el primer bloque crea el archivo y los siguientes se añaden debajo. En
   `codigo/atencion.py`, cada bloque se añade **al final** del fichero.
2. **Predice** en `CUADERNO.md` lo que va a imprimir, respondiendo a las preguntas de la ficha.
   Vale equivocarse; lo que cuenta es el razonamiento. **No ejecutes antes de escribir la predicción.**
   Si el bloque solo define una clase, no imprime nada: tu predicción se comprueba en el bloque siguiente.
3. **Ejecuta** con `uv run codigo/<script>.py` y copia en el cuaderno la salida nueva, junto a tu predicción.
4. **Explica la línea** que señala la ficha, con tus palabras.
5. Si la predicción falló, anota la **sorpresa** y por qué ocurrió.

Al acabar todos los bloques de la misión:

6. Responde la **pregunta de control** sin ejecutar código.
7. Rellena la **tabla de contradicciones** (libro / diapositivas / ejecución) cuando la ficha la pida.
8. Escribe tu **explicación** de la misión (5–8 líneas).
9. Solo entonces abre `soluciones/Mx.md`, corrige y anota en el cuaderno qué tenías mal.

> **No leas el bloque siguiente** hasta haber registrado el resultado del actual. Y no abras las
> soluciones de una misión antes de cerrarla: la actividad funciona porque predices a ciegas.

| #  | Misión                                           | Libro                                  |
| -- | ------------------------------------------------- | -------------------------------------- |
| M1 | Atención simplificada, una consulta              | §3.3.1                                |
| M2 | Todas las consultas a la vez                      | §3.3.2                                |
| M3 | Pesos entrenables Q/K/V                           | §3.4.1                                |
| M4 | `SelfAttention_v1` / `v2` + ejercicio 3.1     | §3.4.2                                |
| M5 | Auditoría: eje del softmax y escalado            | §3.3–§3.4                           |
| M6 | Máscara causal + dropout → `CausalAttention`  | §3.5.1–§3.5.3                       |
| M7 | Duelo de sabotaje                                 | §3.5                                  |
| M8 | Envoltorio y MHA eficiente + ejercicios 3.2 y 3.3 | §3.6                                  |
| M9 | Tu MHA con los pesos reales de GPT-2              | más allá del cap. 3 (anticipa §5.5) |

Los tiempos son **provisionales**: salen de las tasas de la Unidad 4 aplicadas a estas fichas. Se
recalibrarán con la ejecución de referencia de esta unidad. Anota en el cuaderno cuánto te lleva cada
misión: nos sirve para ajustarlos.

Si en clase hicisteis M1–M3 con el agente, puedes seguir aquí desde M4: las fichas usan el mismo
`codigo/atencion.py`. Copia el tuyo a `codigo/` de esta carpeta y comprueba que tiene `inputs`.

## 4. Recomendaciones

- **Ejecuta; no te fíes de una diapositiva.** En esta unidad, alguna afirmación de las diapositivas y
  del libro no coincide con lo que hace el código. Las fichas te piden comprobarlas.
- Las **semillas** (`torch.manual_seed`) y el **orden** en que se crean las matrices fijan los números.
  Si escribes el código a tu manera y salen otros valores, compara el orden antes de pensar en un error.
- Cuando añadas un bloque a `codigo/atencion.py`, vigila la **sangría**: el bloque 4 de M8 va dentro
  de la clase.
- Opcional: haz un commit de git por misión, con los scripts y el cuaderno.
