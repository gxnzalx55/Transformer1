# CUADERNO — Unidad 5 · Mecanismos de atención (M1–M9, versión sin IA)

Fuente: Raschka, *Build a Large Language Model (From Scratch)*, cap. 3

Este cuaderno lo escribes **tú**. Rellena cada campo en orden: la **predicción antes** de ejecutar, el **resultado** copiado de la salida real, y la **corrección** solo después de abrir las soluciones. No borres una predicción equivocada: la diferencia entre lo que esperabas y lo que pasó es lo que más se aprende.

---

## Inicio

- Fecha:
- Sistema operativo, entorno (principal o Mac Intel) y versión de Python:
- Resultado de `uv run herramientas/comprobar_entorno.py`:

### Mis ideas previas (antes de M1)

Responde en una línea cada una, sin mirar nada. Al final de la unidad volverás aquí.

1. ¿La atención elige **una** palabra o mezcla varias?
2. ¿Para qué hacen falta tres matrices Q, K y V?
3. ¿Dividir por √d_k cambia algo importante?
4. ¿La máscara causal hace falta al entrenar o solo al generar texto?
5. ¿Más cabezas de atención significa muchos más parámetros?
6. ¿El dropout se aplica igual al entrenar que al usar el modelo?

---

## M1 · Atención simplificada, una consulta · §3.3.1

### Bloque 1 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 4 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M1.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M2 · Todas las consultas a la vez · §3.3.2

### Bloque 1 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M2.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M3 · Pesos entrenables Q/K/V · §3.4.1

### Bloque 1 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M3.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M4 · `SelfAttention_v1` / `v2` + ejercicio 3.1 · §3.4.2

### Bloque 1 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 4 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M4.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M5 · Auditoría: eje del softmax y escalado · §3.3–§3.4

### Bloque 1 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 2

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| | | | |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M5.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M6 · Máscara causal + dropout → `CausalAttention` · §3.5.1–§3.5.3

### Bloque 1 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 4 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 5 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| | | | |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M6.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M7 · Duelo de sabotaje · §3.5

### Bloque 1 · mis sospechas

- **Líneas que podrían estar mal sin reventar, y su síntoma**:

### Bloque 2 · pruebas de ejemplo

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 · mis pruebas

| Prueba | Propiedad que comprueba | Predicción con la sospechosa | Resultado |
|---|---|---|---|
| | | | |
| | | | |

- **Mi diagnóstico** (qué línea está mal y qué prueba lo destapó), **antes** de revelar:
- **Resultado de `revelar_sospechoso.py`**:

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M7.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M8 · Envoltorio y MHA eficiente + ejercicios 3.2 y 3.3 · §3.6

### Bloque 1 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 4 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 5 de 5

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M8.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## M9 · Tu MHA con los pesos reales de GPT-2 · más allá del cap. 3 (anticipa §5.5)

### Bloque 1 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 2 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 3 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Bloque 4 de 4

- **Predicción** (antes de ejecutar):
- **Resultado** (salida real):
- **Explica esta línea**:
- **Sorpresa** (si la predicción falló: qué y por qué):

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| | | | |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código):
- **Mi explicación de la misión** (5–8 líneas, con tus palabras):
- **Corrección** (después de abrir `soluciones/M9.md`: qué tenía mal y por qué):
- **Tiempo que me ha llevado**:

---

## Resumen final (5 líneas)

1. Qué entra (`[b, T, d_in]`):
2. Qué sale (`[b, T, d_out]`):
3. Las tres decisiones de diseño que importan (escalado por √d_k, máscara causal, número de cabezas):
4. Mi mayor sorpresa:
5. Qué me queda por entender:

### Mis ideas previas, revisadas

Vuelve a las seis preguntas del inicio. ¿Cuáles has cambiado y qué te hizo cambiar?
