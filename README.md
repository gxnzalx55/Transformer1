# Unidad 5 · Mecanismos de atención (M1–M9) — Paquete del alumno

Bienvenido a la práctica de la **Unidad 5: Mecanismos de atención** (Raschka, *Build a Large Language Model From Scratch*, cap. 3, §3.3–§3.6 + misión extra con GPT-2 real), en su versión **sin IA**.

Aquí trabajarás paso a paso con fichas guiadas: escribes el código en bloques pequeños, **predices qué va a salir antes de ejecutar**, ejecutas y explicas lo que ocurre.

---

## 1. Contenido de esta carpeta

| Ruta | Qué es |
| :--- | :--- |
| `LEEME.md` | Guía completa de trabajo, método de predicción y reglas de cada misión |
| `CUADERNO.md` | Tu registro personal de predicciones, resultados, sorpresas y explicaciones |
| `misiones/README.md` | Mapa de las 9 misiones (M1–M9), secciones del libro y diapositivas |
| `misiones/M1.md` … `M9.md` | Fichas de cada misión en Markdown |
| `misiones/Misiones-M1-M9.pdf` | Cuaderno único con las 9 misiones en PDF y marcadores de navegación |
| `codigo/` | Carpeta vacía donde crearás `atencion.py` y tus scripts `m1_…py` … `m9_…py` |
| `herramientas/` | Scripts para comprobar el entorno y generar el reto de sabotaje de M7 |
| `soluciones/M1.md` … `M9.md` | Salidas esperadas y respuestas comentadas (**ábrelas solo al terminar cada misión**) |
| `pyproject.toml`, `uv.lock`, `entornos/` | Configuración del entorno Python gestionado con `uv` |

---

## 2. Arranque rápido (al empezar la clase)

1. **Abre una terminal dentro de esta carpeta** (donde está este `README.md`).
2. **Instala `uv`** si aún no lo tienes:
   - **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - **macOS / Linux:**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```
3. **Crea el entorno bloqueado:**
   - **Windows x64, Mac Apple Silicon (M1–M4) o Linux x64:**
     ```bash
     uv sync --frozen
     ```
   - **Mac con procesador Intel (`uname -m` = `x86_64`):**
     ```bash
     uv sync --frozen --project entornos/macos-intel
     ```
4. **Comprueba que todo funciona:**
   ```bash
   uv run herramientas/comprobar_entorno.py
   ```
   *(En Mac Intel añade `--project entornos/macos-intel` detrás de `uv run`.)*
   Deberías ver `OK` en **M1–M8** y `OMITIDO` en **M9** (GPT-2 se descarga solo cuando ejecutes el bloque 1 de M9, ≈ 548 MB).

---

## 3. Cómo empezar la Misión 1

1. Lee `LEEME.md` para conocer el ciclo de trabajo (**Leer → Predecir → Ejecutar → Explicar**).
2. Abre `misiones/M1.md` (o `misiones/Misiones-M1-M9.pdf`) y `CUADERNO.md`.
3. En **M7 (Reto de sabotaje)**, recuerda generar tu archivo sospechoso con `uv run herramientas/sorteo_sospechoso.py` y no abrir `codigo/m7_sospechoso.py` hasta haber escrito tu diagnóstico.

¡Buen trabajo!
