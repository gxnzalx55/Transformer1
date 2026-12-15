# CUADERNO — Unidad 5 · Mecanismos de atención (M1–M9, versión sin IA)

Fuente: Raschka, *Build a Large Language Model (From Scratch)*, cap. 3

Este cuaderno lo escribes **tú**. Rellena cada campo en orden: la **predicción antes** de ejecutar, el **resultado** copiado de la salida real, y la **corrección** solo después de abrir las soluciones. No borres una predicción equivocada: la diferencia entre lo que esperabas y lo que pasó es lo que más se aprende.

---

## Inicio

- Fecha: 2026-12-12 (M1–M6) · 2026-12-15 (M7–M9)
- Sistema operativo, entorno (principal o Mac Intel) y versión de Python: Windows 11 Pro (AMD64) · entorno principal (`uv sync --frozen`) · Python 3.14.2 · torch 2.15.0+cpu
- Resultado de `uv run herramientas/comprobar_entorno.py`: M1–M9 **OK** → «Todo bien.»

### Mis ideas previas (antes de M1)

Responde en una línea cada una, sin mirar nada. Al final de la unidad volverás aquí.

1. ¿La atención elige **una** palabra o mezcla varias? → Creo que elige la palabra más importante de la frase para cada token.
2. ¿Para qué hacen falta tres matrices Q, K y V? → No lo tengo claro; supongo que para tener más parámetros y que el modelo aprenda más.
3. ¿Dividir por √d_k cambia algo importante? → Me parece un ajuste numérico menor; no debería cambiar mucho.
4. ¿La máscara causal hace falta al entrenar o solo al generar texto? → Solo al generar, porque es cuando no existen las palabras siguientes.
5. ¿Más cabezas de atención significa muchos más parámetros? → Sí, cada cabeza tiene sus propias matrices.
6. ¿El dropout se aplica igual al entrenar que al usar el modelo? → Creo que sí, es parte de la red.

---

## M1 · Atención simplificada, una consulta · §3.3.1

### Bloque 1 de 4

- **Predicción** (antes de ejecutar): `inputs` es `[6, 3]`: cada fila un token, cada columna una dimensión del embedding. Las más parecidas: *journey* `[0.55, 0.87, 0.66]` y *starts* `[0.57, 0.85, 0.64]`.
- **Resultado** (salida real): el bloque no imprime nada (se comprueba en el bloque 2).
- **Explica esta línea**: `inputs = torch.tensor(...)` crea un tensor 6×3 con los embeddings de la frase. Va en `atencion.py` y no en el script para tener una única copia de los datos y las clases que todas las misiones importan (`from atencion import inputs`).
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 4

- **Predicción** (antes de ejecutar): la más alta, *journey* (consigo mismo); la segunda, *starts*. Las puntuaciones no suman nada fijo; unos 6,5.
- **Resultado** (salida real): `ω2 = [0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]`; orden `[1, 2, 5, 0, 3, 4]`. Suman 6,56.
- **Explica esta línea**: `torch.dot(x_i, query)` multiplica los dos vectores componente a componente y suma: un solo número. Es grande cuando los vectores apuntan en la misma dirección y tienen componentes grandes, por eso mide similitud.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 de 4

- **Predicción** (antes de ejecutar): no dan lo mismo; el softmax premia más a la más alta. Softmax a mano y `torch.softmax` coinciden. Ningún peso será 0.
- **Resultado** (salida real): por la suma `[0.1455, 0.2278, 0.2249, 0.1285, 0.1077, 0.1656]` (suma 1.0000001); softmax a mano = `torch.softmax` = `[0.1385, 0.2379, 0.2333, 0.1240, 0.1082, 0.1581]` (suma 1.0).
- **Explica esta línea**: `torch.exp(x) / torch.exp(x).sum(dim=0)` — la exponencial agranda mucho las diferencias entre números grandes y convierte los negativos en números pequeños pero positivos; al dividir por la suma, los pesos son positivos y suman 1.
- **Sorpresa** (si la predicción falló: qué y por qué): la suma con la división da `1.0000001`, no 1 exacto: redondeo de `float32`.

### Bloque 4 de 4

- **Predicción** (antes de ejecutar): 3 dimensiones; se parecerá más a *journey*, que es el que más peso recibe; la comparación con `attn_weights_2 @ inputs` dará `True`.
- **Resultado** (salida real): `z(2) = [0.4419, 0.6515, 0.5683]`; «Igual con un producto matricial: True».
- **Explica esta línea**: `context_vec_2 += attn_weights_2[i] * x_i` suma cada token escalado por su peso. La atención no elige una palabra: mezcla todas, dando más peso a las más parecidas a la consulta.
- **Sorpresa** (si la predicción falló: qué y por qué): z(2) se parece más a *journey*, pero queda bastante lejos de todos: al ser una media de 6 vectores con pesos parecidos (0,11–0,24) se acerca al «centro» de la frase.

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): con la consulta «Your», el peso mayor iría al propio *Your*: su producto escalar consigo mismo (0,9995) es mayor que con cualquier otro (*journey* 0,9544). Confirmado en la fila 0 de la M2.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): Para un token consulta (*journey*) se calcula cuánto se parece a cada token de la frase con el producto escalar. Esas puntuaciones se convierten en pesos que suman 1 con un softmax, que además favorece a las puntuaciones altas y nunca da pesos negativos ni cero. El vector de contexto z(2) es la suma de todos los tokens multiplicados por su peso: una mezcla, no una elección. El bucle equivale a un único producto `pesos @ inputs`.
- **Corrección** (después de abrir `soluciones/M1.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; comparando con la salida, acerté todo. Matiz: z(2) no «se parece» a *journey* tanto como pensaba, es casi una media de toda la frase.
- **Tiempo que me ha llevado**: no medido

---

## M2 · Todas las consultas a la vez · §3.3.2

### Bloque 1 de 2

- **Predicción** (antes de ejecutar): `[6, 6]`; simétrica porque el producto escalar es conmutativo; la fila 2 ya la conozco de la M1.
- **Resultado** (salida real): matriz 6×6 simétrica; fila 2 = `[0.9544, 1.4950, 1.4754, 0.8434, 0.7070, 1.0865]` (la ω2 de M1). «Bucle == producto matricial: True».
- **Explica esta línea**: `inputs @ inputs.T` — `inputs` es `[6, 3]` e `inputs.T` es `[3, 6]`; el resultado es `[6, 6]` y el elemento `(i, j)` es el producto escalar del token i con el token j.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 2

- **Predicción** (antes de ejecutar): `dim=-1`; con `dim=0` sumarían 1 las columnas. `all_context_vecs` será `[6, 3]` y la fila 2 ≈ `[0.44, 0.65, 0.57]`.
- **Resultado** (salida real): cada fila suma 1; vectores de contexto `[6, 3]`; fila 2 = `[0.4419, 0.6515, 0.5683]`.
- **Explica esta línea**: `torch.softmax(attn_scores_mat, dim=-1)` — `dim=-1` es la última dimensión, las columnas dentro de cada fila: cada fila (cada consulta) se normaliza por separado y reparte su atención entre los 6 tokens.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): no. Cada fila se normaliza con su propia suma de exponenciales, así que `w[i, j] ≠ w[j, i]` en general (p. ej. `w[0,1] = 0.2006` y `w[1,0] = 0.1385`).
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): La M1 hecha para los 6 tokens a la vez. `inputs @ inputs.T` da todas las puntuaciones de una vez, en una matriz 6×6 simétrica. El softmax por filas (`dim=-1`) convierte cada fila en los pesos de una consulta, y `pesos @ inputs` da los 6 vectores de contexto. La fila 2 reproduce exactamente la M1. Los pesos dejan de ser simétricos porque cada fila se normaliza por separado.
- **Corrección** (después de abrir `soluciones/M2.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté todo. Me faltaba ver que los pesos ya no son simétricos aunque las puntuaciones sí.
- **Tiempo que me ha llevado**: no medido

---

## M3 · Pesos entrenables Q/K/V · §3.4.1

### Bloque 1 de 2

- **Predicción** (antes de ejecutar): `query_2` `[2]`; `keys` y `values` `[6, 2]`. Hacen falta tres matrices para que el mismo token tenga tres papeles: buscar (Q), ser buscado (K) y aportar contenido (V).
- **Resultado** (salida real): `query_2 = [0.4306, 1.4551]`; `keys: (6, 2)`, `values: (6, 2)`.
- **Explica esta línea**: `query_2 = x_2 @ W_query` proyecta el vector de 3 dimensiones a un espacio de 2: cada componente de salida es una combinación lineal de las 3 de entrada.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 2

- **Predicción** (antes de ejecutar): probablemente *journey* siga siendo el más pesado, aunque no está garantizado. z(2) tendrá 2 dimensiones y no se parecerá al de la M1. Sin dividir por √2, los pesos estarían más concentrados.
- **Resultado** (salida real): ω22 = 1.8524; puntuaciones `[1.2705, 1.8524, 1.8111, 1.0795, 0.5577, 1.5440]`; pesos `[0.1500, 0.2264, 0.2199, 0.1311, 0.0906, 0.1820]`; `z(2) = [0.3061, 0.8210]`.
- **Explica esta línea**: `torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)` divide las puntuaciones por √d_k antes del softmax para mantenerlas en una escala razonable: si crecen con d_k, el softmax se satura en un solo token y los gradientes se hacen muy pequeños (se comprueba en la M5).
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): solo cambia z(2), que se multiplica por 2. Las puntuaciones dependen solo de Q y K, así que puntuaciones y pesos no cambian; z(2) es una combinación lineal de los valores, que se han duplicado.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): Cada token se proyecta con tres matrices entrenables: consulta, clave y valor. La puntuación ya no compara un token con otro directamente, sino consulta · clave, y se divide por √d_k antes del softmax. El vector de contexto mezcla los valores, no las entradas, y tiene d_out = 2 dimensiones. Con matrices aleatorias (semilla 123) *journey* sigue recibiendo el mayor peso, pero eso ya no está garantizado: lo deciden los pesos aprendidos.
- **Corrección** (después de abrir `soluciones/M3.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté. Lo de √d_k lo dije sin saber por qué; lo entendí en la M5.
- **Tiempo que me ha llevado**: no medido

---

## M4 · `SelfAttention_v1` / `v2` + ejercicio 3.1 · §3.4.2

### Bloque 1 de 4

- **Predicción** (antes de ejecutar): con la semilla 123, la fila 2 de `SelfAttention_v1(3, 2)` será el z(2) de la M3: mismas matrices, mismo cálculo.
- **Resultado** (salida real): solo define la clase; no imprime nada.
- **Explica esta línea**: `keys.shape[-1]` es la última dimensión de `keys`, es decir d_k (= d_out = 2); se usa para escalar por √d_k.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 4

- **Predicción** (antes de ejecutar): `v1` y `v2` no darán lo mismo (otra inicialización); `W_query.weight` de `v2` será `[2, 3]`, la traspuesta de la de `v1`.
- **Resultado** (salida real): solo define la clase; no imprime nada.
- **Explica esta línea**: `nn.Linear(d_in, d_out, bias=qkv_bias)` guarda una matriz `weight` `[d_out, d_in]` (y un `bias` `[d_out]` si `qkv_bias=True`) y calcula `x @ weight.T + bias`. Se inicializa con Kaiming uniforme, no con `torch.rand`.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 de 4

- **Predicción** (antes de ejecutar): salidas `[6, 2]`; la fila 2 de `v1` coincide con la M3; `W_query` de `v1` `(3, 2)` y de `v2` `(2, 3)`.
- **Resultado** (salida real): `v1` fila 2 = `[0.3061, 0.8210]` (= z(2) de M3); `v2` fila 1 = `[-0.0739, 0.0713]`; `W_query de v1: (3, 2)`, `W_query de v2: (2, 3)`.
- **Explica esta línea**: `sa_v2.W_query.weight.shape` es `(2, 3)` porque `nn.Linear` guarda `[salida, entrada]`: cada fila es la neurona de una salida, y `F.linear` calcula `x @ W.T` de forma eficiente.
- **Sorpresa** (si la predicción falló: qué y por qué): las salidas de `v2` son mucho más pequeñas y algunas negativas: Kaiming da pesos pequeños centrados en 0, mientras que `torch.rand` da todos positivos en [0, 1).

### Bloque 4 de 4

- **Predicción** (antes de ejecutar): imprimirá `True`; sin `.T` daría un error de forma (`[2, 3]` frente a `[3, 2]`).
- **Resultado** (salida real): `v1 == v2: True`.
- **Explica esta línea**: `sa_v1.W_query.copy_(sa_v2.W_query.weight.T)` — `v1` hace `x @ W` con `W` `[d_in, d_out]` y `v2` hace `x @ weight.T`; para que calculen lo mismo hay que copiar la traspuesta.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): `SelfAttention_v2(3, 2)`: 3 matrices 2×3 = **18** parámetros. Con `qkv_bias=True`: 18 + 3·2 = **24**.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): La atención de la M3 se empaqueta en un `nn.Module` que procesa todas las consultas a la vez. `v1` usa `nn.Parameter` con `torch.rand`; `v2` usa `nn.Linear`, con mejor inicialización y sesgo opcional. Hacen el mismo cálculo, pero `nn.Linear` guarda la matriz traspuesta (`[salida, entrada]`). El ejercicio 3.1 lo demuestra: copiando los pesos de `v2` traspuestos en `v1`, las salidas coinciden exactamente.
- **Corrección** (después de abrir `soluciones/M4.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté formas y el `True`. No esperaba que `v2` diera valores tan pequeños y negativos (inicialización de Kaiming).
- **Tiempo que me ha llevado**: no medido

---

## M5 · Auditoría: eje del softmax y escalado · §3.3–§3.4

### Bloque 1 de 2

- **Predicción** (antes de ejecutar): con `dim=0` solo suman 1 las columnas; las filas sumarán alrededor de 1, sin ser exactamente 1.
- **Resultado** (salida real): `dim=0`: filas `[0.9732, 1.0347, 1.0331, 0.9839, 0.9733, 1.0018]`, columnas todas 1. `dim=-1`: filas todas 1.
- **Explica esta línea**: `torch.softmax(scores, dim=0)` normaliza cada columna: reparte el peso de una **clave** entre todas las consultas. La atención de una consulta es su fila, y debe sumar 1 sobre las claves, así que el eje correcto es `dim=-1`.
- **Sorpresa** (si la predicción falló: qué y por qué): el error apenas se nota (las filas suman entre 0,97 y 1,03): no revienta ni da formas raras, así que pasa desapercibido si no se comprueba.

### Bloque 2 de 2

- **Predicción** (antes de ejecutar): la varianza de q·k crece como d_k; tras dividir por √d_k se queda en ≈ 1; sin escalar y con d_k = 1024 el mayor peso será casi 1.
- **Resultado** (salida real): d_k = 4 → 4.0 / 0.99; d_k = 64 → 64.1 / 1.00; d_k = 1024 → 1031.2 / 1.01. Máximo del softmax sin escalar `1.0`; escalado `0.4096`.
- **Explica esta línea**: `(s / d_k**0.5).var()` — q·k es la suma de d_k productos de varianza 1, así que su varianza es d_k. Dividir por una constante c divide la varianza por c²; con c = √d_k, la varianza queda d_k / d_k = 1. Dividir por d_k dejaría varianza 1/d_k, demasiado pequeña.
- **Sorpresa** (si la predicción falló: qué y por qué): sin escalar, el máximo es exactamente `1.0`: el softmax está totalmente saturado (un *one-hot*).

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| Eje del softmax | `dim=-1`: cada fila suma 1 | diap. 26 y 32: `dim=-1`, filas suman 1 (coincide). Diap. 48: con `dim=0` las filas «no suman 1, p. ej. **0.789**» | `dim=0` solo normaliza columnas; las filas suman **0,97–1,03**: el ejemplo de 0.789 exagera, el error es mucho más silencioso (la diap. 49 sí da mis valores) |
| Escalado √d_k | evita gradientes pequeños por saturación | diap. 27–28: var(q·k) crece como d_k y √d_k la deja en 1; `4 4 0.99 \| 64 64 1.0 \| 1024 1031 1.01`; máx. 1. y 0.4096 | igual: 4.0/0.99, 64.1/1.00, 1031.2/1.01; máx. 1.0 y 0.4096 (coincide) |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): varianza 64 → desviación típica **√64 = 8**.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): Dos detalles pequeños que cambian mucho. El softmax debe ir sobre la última dimensión: así cada consulta reparte su atención entre las claves. Con `dim=0` el código funciona igual, pero calcula otra cosa, y el error casi no se ve. El producto q·k de vectores aleatorios tiene varianza d_k; sin escalar, con d_k grande el softmax se satura en un solo token. Dividir por √d_k devuelve la varianza a 1 y mantiene los pesos repartidos.
- **Corrección** (después de abrir `soluciones/M5.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté. Me sorprendió lo poco que se nota el error de `dim=0`.
- **Tiempo que me ha llevado**: no medido

---

## M6 · Máscara causal + dropout → `CausalAttention` · §3.5.1–§3.5.3

### Bloque 1 de 5

- **Predicción** (antes de ejecutar): las formas A y B coinciden; la fila 2 tiene 2 pesos distintos de 0 y la fila 1, uno (peso 1).
- **Resultado** (salida real): fila 2 = `[0.5517, 0.4483, 0, 0, 0, 0]`; «Forma A == forma B: True».
- **Explica esta línea**: `attn_scores.masked_fill(mask.bool(), -torch.inf)` pone `-inf` en las posiciones futuras. El softmax hace `exp(-inf) = 0`, así que esos pesos son 0 y el resto se normaliza solo. Con `0` no valdría: `exp(0) = 1` y el futuro seguiría recibiendo peso.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 5

- **Predicción** (antes de ejecutar): sin reasignar, `s[0, 1]` conserva el valor original; con `diagonal=0`, la fila 1 sale `nan`.
- **Resultado** (salida real): sin reasignar `s[0, 1] = 0.0716`; reasignando `-inf`; fila 1 con `diagonal=0` = `[nan, nan, nan, nan, nan, nan]`.
- **Explica esta línea**: `s.masked_fill(mask.bool(), -torch.inf)` devuelve un tensor **nuevo** y no modifica `s`; si no se guarda el resultado, se pierde. Haría falta `s = s.masked_fill(...)` o la versión en el sitio, `masked_fill_`.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 de 5

- **Predicción** (antes de ejecutar): alrededor de 0,5 de ceros; los que sobreviven valen 2; en `eval()` no cambia nada.
- **Resultado** (salida real): fila 1 = `[2, 2, 0, 2, 2, 0]`; fracción de ceros 0.4167; sobreviven `[2.]`; «En eval() no cambia nada: True».
- **Explica esta línea**: `dropout.eval()` pasa el módulo a modo evaluación, en el que el dropout es la identidad. Al entrenar apaga elementos al azar y reescala por 1/(1-p) para que la media no cambie; al usar el modelo se quieren salidas deterministas con toda la información.
- **Sorpresa** (si la predicción falló: qué y por qué): ha salido 0,417, no 0,5: cada elemento se apaga con probabilidad 0,5, pero en una matriz de 36 elementos la fracción real varía.

### Bloque 4 de 5

- **Predicción** (antes de ejecutar): hace falta `transpose(1, 2)` porque `keys` es 3D `[b, T, d]` y solo se trasponen las dos últimas dimensiones; `mask` no será un parámetro, sino un *buffer*.
- **Resultado** (salida real): solo define la clase; no imprime nada.
- **Explica esta línea**: `self.register_buffer("mask", torch.triu(...))` registra la máscara como *buffer*: forma parte del estado del módulo (se mueve con `.to(device)` y se guarda en `state_dict`), pero no es un parámetro (no recibe gradientes ni lo actualiza el optimizador).
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 5 de 5

- **Predicción** (antes de ejecutar): salida `[2, 6, 2]`; las dos frases del lote darán lo mismo; `mask` no está en `named_parameters()`, pero sí en `state_dict()`.
- **Resultado** (salida real): `Forma: (2, 6, 2)`; primera fila `[-0.4519, 0.2216]`; parámetros `['W_query.weight', 'W_key.weight', 'W_value.weight']`; `state_dict: ['mask', 'W_query.weight', 'W_key.weight', 'W_value.weight']`.
- **Explica esta línea**: `list(ca.state_dict())` lista todo lo que se guarda al serializar el modelo: los parámetros y los *buffers*. Interesa que la máscara viaje con el modelo para que, al cargarlo o moverlo a GPU, esté en el mismo dispositivo que los datos y no haya que reconstruirla.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| Dropout p = 0,5 | «aproximadamente la mitad» a cero; supervivientes ×2 | diap. 65: «about half the entries → 0» con la fila `[2, 2, 0, 2, 2, 0]`; diap. 67: 0.5007 de ceros con 100 000 pesos | 41,7 % de ceros en la matriz 6×6 (misma fila `[2, 2, 0, 2, 2, 0]`): con 36 elementos «la mitad» es solo aproximado; con 100 000 sí sale 0.5007 |
| Máscara con `-inf` | equivale a poner 0 y renormalizar | diap. 61 y 63: fila 1 `[0.5517, 0.4483, 0, …]` por los dos caminos, `allclose` → `True` | igual: forma A == forma B: `True` (coincide) |
| Trampas de la máscara | — | diap. 68–69: sin reasignar `s[0, 1]` sigue con su valor (*leak*); `diagonal=0` → fila 0 `[nan, nan]` | sin reasignar `s[0, 1] = 0.0716`; con `diagonal=0` la primera fila es toda `nan` (coincide) |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): la **última** fila (*step*): ya puede ver todos los tokens, así que la máscara no le tapa nada.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): La atención causal impide que cada token mire a los siguientes. Lo más limpio es poner `-inf` en el triángulo superior antes del softmax, que equivale a poner ceros y renormalizar. Hay dos trampas: `masked_fill` sin reasignar no hace nada, y `diagonal=0` tapa una fila entera y da NaN. El dropout apaga pesos al azar al entrenar y reescala por 1/(1-p); en `eval()` desaparece. `CausalAttention` lo junta todo para lotes `[b, T, d]`, con la máscara como *buffer*.
- **Corrección** (después de abrir `soluciones/M6.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté casi todo. El dropout no da exactamente un 50 % de ceros (41,7 %): es aleatorio.
- **Tiempo que me ha llevado**: no medido

---

## M7 · Duelo de sabotaje · §3.5

### Bloque 1 · mis sospechas

- **Líneas que podrían estar mal sin reventar, y su síntoma**: `diagonal=1` de la máscara, `-torch.inf`, `dim=-1` del softmax, la escala `**0.5` y `transpose(1, 2)`. Máscara, escala o `dim` → valores distintos con la forma correcta; una fila entera tapada → NaN; `transpose` → forma mala o error.

### Bloque 2 · pruebas de ejemplo

- **Predicción** (antes de ejecutar): la buena pasa las dos. Si la sospechosa también, solo se descartan errores de forma y de NaN; siguen siendo posibles los que solo cambian valores (máscara, escala, `dim`).
- **Resultado** (salida real): `prueba_forma` y `prueba_sin_nan` pasan con la buena **y** con la sospechosa.
- **Explica esta línea**: `return not torch.isnan(...).any().item()` — `isnan` marca cada NaN, `.any()` dice si hay alguno, `.item()` lo convierte en `bool` y `not` lo invierte: `True` si no hay ningún NaN. Destaparía una máscara que tape una fila entera (`diagonal=0`).
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 · mis pruebas

| Prueba | Propiedad que comprueba | Predicción con la sospechosa | Resultado |
|---|---|---|---|
| `prueba_igual_que_buena` | misma semilla y datos → misma salida que la buena | falla si el error cambia valores | pasa |
| `prueba_causal` | cambiar los últimos tokens no cambia la salida de los primeros | falla si la máscara está mal | pasa |
| `prueba_menos_tokens` | funciona con `T < context_length` | falla si no se recorta la máscara | **REVIENTA** (`RuntimeError`) |
| `prueba_dropout_train` | en `.train()` con dropout, misma semilla → misma salida | falla si el dropout está mal colocado | pasa |

- **Mi diagnóstico** (qué línea está mal y qué prueba lo destapó), **antes** de revelar: la máscara no se recorta a `[:num_tokens, :num_tokens]`. Con 4 tokens, la máscara 6×6 no encaja con las puntuaciones 4×4 → `RuntimeError`. Lo destapa `prueba_menos_tokens`. Encaja con las demás: con `T = context_length` la máscara entera es la correcta y todas pasan.
- **Resultado de `revelar_sospechoso.py`**: línea original `self.mask.bool()[:num_tokens, :num_tokens]` → con error `self.mask.bool()`. Sus pruebas de referencia: solo `secuencia_corta` revienta (`RuntimeError`); el resto pasan. **Diagnóstico correcto.**

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): con dropout 0.0, ninguna: el dropout es la identidad y el código da lo mismo en cualquier posición. Solo lo destaparía una prueba con dropout > 0 en `.train()`, como `prueba_dropout_train`.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): El objetivo era encontrar un error escondido sin leer el código, solo con pruebas. Cada prueba comprueba una propiedad que debe cumplir la atención causal: forma, ausencia de NaN, igualdad con la buena, causalidad, secuencias cortas y dropout en entrenamiento. Una prueba que falla con la sospechosa y pasa con la buena delata el error. Aquí, la máscara sin recortar solo se nota cuando entran menos tokens que `context_length`. Lección: un error puede esconderse en un caso que los ejemplos habituales no prueban, y un buen diagnóstico explica también las pruebas que pasan.
- **Corrección** (después de abrir `soluciones/M7.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; `revelar_sospechoso.py` confirma el diagnóstico.
- **Tiempo que me ha llevado**: no medido

---

## M8 · Envoltorio y MHA eficiente + ejercicios 3.2 y 3.3 · §3.6

### Bloque 1 de 5

- **Predicción** (antes de ejecutar): con 2 cabezas de `d_out = 2` y el lote `[2, 6, 3]`, la salida será `[2, 6, 4]`.
- **Resultado** (salida real): solo define la clase; se comprueba en el bloque 2.
- **Explica esta línea**: `torch.cat([head(x) for head in self.heads], dim=-1)` une las salidas `[b, T, d_out]` de cada cabeza por la última dimensión → `[b, T, num_heads·d_out]`.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 2 de 5

- **Predicción** (antes de ejecutar): `[2, 6, 4]`. Las 2 primeras columnas coincidirán con la `CausalAttention` de la M6: la primera cabeza se crea con la misma semilla 123. Ejercicio 3.2: con `d_out=1`, `[2, 6, 2]`; sí lo resuelve.
- **Resultado** (salida real): `Envoltorio, forma: (2, 6, 4)`; primera fila `[-0.4519, 0.2216, 0.4772, 0.1063]` (las 2 primeras = M6); «Ejercicio 3.2, forma: (2, 6, 2)».
- **Explica esta línea**: con `d_out=1` cada cabeza da 1 dimensión, y al concatenar 2 cabezas salen 2·1 = 2.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 de 5

- **Predicción** (antes de ejecutar): `head_dim = 64`. Sin contar `out_proj`, los mismos parámetros que un envoltorio equivalente (3·768·768), repartidos de otra forma.
- **Resultado** (salida real): solo define el principio de la clase; `head_dim: 64` se ve en el bloque 5.
- **Explica esta línea**: `self.head_dim = d_out // num_heads` es el tamaño de cada cabeza. `d_out` tiene que ser divisible por `num_heads` para repartirse en trozos enteros iguales; si no, el `view` fallaría.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 4 de 5

- **Predicción** (antes de ejecutar): tras `.view(...).transpose(1, 2)`, `queries` es `[2, 2, 6, 1]`. Hace falta `.contiguous()` porque `transpose` deja la memoria desordenada y `view` necesita memoria contigua.
- **Resultado** (salida real): completa la clase; se comprueba en el bloque 5.
- **Explica esta línea**: `keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)` — `view` parte `d_out` en `(num_heads, head_dim)` → `[b, T, h, d_h]`; `transpose(1, 2)` intercambia `T` y `h` → `[b, h, T, d_h]`, para calcular todas las cabezas en paralelo con un solo `@`.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 5 de 5

- **Predicción** (antes de ejecutar): la MHA no dará la misma primera fila que el envoltorio: los pesos se reparten distinto y además está `out_proj`. *Strides* `(24, 12, 4, 1)` y, tras `transpose(1, 2)`, `(24, 4, 12, 1)`. Ejercicio 3.3: 3·768² + (768² + 768) = 2 360 064.
- **Resultado** (salida real): MHA `(2, 6, 2)`, primera fila `[0.3190, 0.4858]`; *strides* `(24, 12, 4, 1) -> (24, 4, 12, 1)`, contiguo `False`; `view` falla («view size is not compatible…»); con `.contiguous()`: `(1, 3, 8)`; `head_dim: 64`, parámetros `2360064`.
- **Explica esta línea**: `t.contiguous().view(1, 3, 8)` — `.contiguous()` copia el tensor a memoria ordenada según su forma actual; `view` solo reinterpreta la memoria sin copiar, y tras `transpose` los *strides* no lo permiten.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): 2 360 064 + 3·768 = **2 362 368** (lo confirma la M9).
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): La atención multicabeza ejecuta varias atenciones causales en paralelo y concatena sus salidas. El envoltorio lo hace con una lista de `CausalAttention`, una detrás de otra. `MultiHeadAttention` lo hace de una vez: una sola proyección para Q, K y V, que se parte en cabezas con `view` + `transpose`, y luego se juntan con `transpose` + `contiguous` + `view` y se mezclan con `out_proj`. El número de parámetros no depende del número de cabezas, sino de d_in y d_out: para GPT-2 pequeño son 2 360 064 sin sesgo en QKV.
- **Corrección** (después de abrir `soluciones/M8.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté todo, incluidos los *strides*.
- **Tiempo que me ha llevado**: no medido

---

## M9 · Tu MHA con los pesos reales de GPT-2 · más allá del cap. 3 (anticipa §5.5)

### Bloque 1 de 4

- **Predicción** (antes de ejecutar): 6 tokens (cada palabra, uno). `c_attn` `(768, 2304)`: 768 de entrada y 3·768 de salida (Q, K y V juntas).
- **Resultado** (salida real): `IDs: [[7120, 7002, 4940, 351, 530, 2239]]` → `'Your', ' journey', ' starts', ' with', ' one', ' step'`; `c_attn: (768, 2304)`, `c_proj: (768, 768)`.
- **Explica esta línea**: `capa0 = gpt2.h[0].attn` — `gpt2.h` es la `ModuleList` con los 12 bloques *transformer*; `h[0]` es el primero (capa 0) y `.attn` su atención multicabeza, con `c_attn` y `c_proj`.
- **Sorpresa** (si la predicción falló: qué y por qué): el espacio va pegado delante de cada palabra (`' journey'`): el tokenizador BPE de GPT-2 lo incluye en el token.

### Bloque 2 de 4

- **Predicción** (antes de ejecutar): 2 362 368 parámetros (pregunta de control de la M8). Hace falta trasponer porque GPT-2 y `nn.Linear` guardan la matriz en orientaciones opuestas.
- **Resultado** (salida real): `Parámetros de tu MHA: 2362368`.
- **Explica esta línea**: `lineal.weight.copy_(W.T)` — `Conv1D` de GPT-2 calcula `x @ W + b` con `W` `[entrada, salida]`; `nn.Linear` guarda `[salida, entrada]` y calcula `x @ weight.T + b`, así que hay que copiar `W.T`. Como aquí es 768×768, sin `.T` no daría error, pero el resultado estaría mal.
- **Sorpresa** (si la predicción falló: qué y por qué): —

### Bloque 3 de 4

- **Predicción** (antes de ejecutar): `(1, 6, 768)`. Igual salvo redondeo de coma flotante, del orden de 1e-7.
- **Resultado** (salida real): `Forma: (1, 6, 768)`; diferencia máxima `0.0`; `¿Iguales? (atol=1e-5): True`.
- **Explica esta línea**: `gpt2.h[0].ln_1.register_forward_hook(...)` — un *hook* es una función que PyTorch llama cuando un módulo termina su `forward`, con `(módulo, entrada, salida)`; sirve para espiar valores intermedios sin tocar el modelo. Se engancha a `ln_1` porque el bloque hace `attn(ln_1(x))`: la salida de la *LayerNorm* es exactamente lo que entra en la atención. De la atención se captura la salida, que es una tupla (`o[0]`).
- **Sorpresa** (si la predicción falló: qué y por qué): la diferencia ha sido exactamente `0.0`, ni siquiera 1e-7: mi clase hace las mismas operaciones en el mismo orden que la implementación `eager` de GPT-2 (en Mac Intel puede salir distinta la sexta cifra decimal).

### Bloque 4 de 4

- **Predicción** (antes de ejecutar): `A` `(12, 12, 6, 6)`; las filas suman 1 y el triángulo superior es 0; al primer token irá más de 1/6; habrá alguna cabeza que mire casi siempre al token anterior.
- **Resultado** (salida real): `Forma: (12, 12, 6, 6)`; cada fila suma 1: `True`; máximo del triángulo superior `0.0`; peso al primer token por capa `[0.3595, 0.5750, 0.5926, 0.6436, 0.6783, 0.8047, 0.7838, 0.8391, 0.8371, 0.8853, 0.9122, 0.7606]`; cabeza de token anterior: capa 4, cabeza 11 (0.9999).
- **Explica esta línea**: `A[:, :, 1:, 0].mean(dim=(1, 2))` — todas las capas, todas las cabezas, las consultas desde el segundo token (la fila 0 solo puede mirarse a sí misma y daría siempre 1) y la columna 0 (el primer token como clave). Queda `[12, 12, 5]`; la media sobre cabezas y consultas deja un valor por capa, `[12]`.
- **Sorpresa** (si la predicción falló: qué y por qué): el peso al primer token es enorme (hasta 0,91 en la capa 10) y crece con la profundidad. El primer token actúa como «sumidero de atención»: las cabezas que no tienen nada útil que mirar descargan ahí su peso.

### Tabla de contradicciones

| Qué | Libro | Diapositiva | Mi ejecución |
|---|---|---|---|
| Parámetros de la atención de GPT-2 | ej. 3.3: 2 360 064 (sin sesgo en QKV) | diap. 85–86: `MultiHeadAttention(768, 768, …, num_heads=12)` «configuración de GPT-2 124M», **2 360 064**, y diap. 88 la enchufa así en el bloque | GPT-2 real tiene sesgo en Q, K y V: hace falta `qkv_bias=True` → **2 362 368**; con la configuración de la diapositiva no se pueden cargar los sesgos de `c_attn` |
| Orientación de las matrices | `nn.Linear` guarda `[salida, entrada]` | no lo menciona | GPT-2 (`Conv1D`) guarda `[entrada, salida]`: hay que trasponer (`c_attn` es `(768, 2304)`) |
| Entrada de la atención | — | diap. 87–88: *pre-norm*, `x + att(norm1(x))` | por eso el *hook* va en `ln_1`: su salida es lo que entra en la atención; mi MHA da diferencia `0.0` (coincide) |

### Cierre de la misión

- **Pregunta de control** (sin ejecutar código): la **última** posición (*step*): con máscara ya ve todos los tokens, así que quitarla no le cambia nada; las demás pasarían a ver el futuro.
- **Mi explicación de la misión** (5–8 líneas, con tus palabras): Mi `MultiHeadAttention` del capítulo 3 es la misma que usa GPT-2. Basta partir `c_attn` en Q, K y V, trasponer (GPT-2 guarda `[entrada, salida]`) y copiar también `c_proj` y los sesgos. Con *hooks* capturo lo que entra y sale de la atención de la capa 0 en una pasada real, y mi clase da exactamente la misma salida. Mirando los pesos de las 12×12 cabezas se ven propiedades conocidas (filas que suman 1, máscara causal) y otras nuevas: mucho peso al primer token y una cabeza (capa 4, cabeza 11) que mira casi siempre al token anterior.
- **Corrección** (después de abrir `soluciones/M9.md`: qué tenía mal y por qué): Sin `soluciones/` todavía; acerté. Esperaba una diferencia de ~1e-7 y fue 0.0; no esperaba tanto peso en el primer token.
- **Tiempo que me ha llevado**: no medido

---

## Resumen final (5 líneas)

1. Qué entra (`[b, T, d_in]`): un lote de b secuencias de T tokens, cada uno con un embedding de d_in dimensiones.
2. Qué sale (`[b, T, d_out]`): un vector de contexto por token: una mezcla ponderada de los valores de ese token y de los anteriores.
3. Las tres decisiones de diseño que importan (escalado por √d_k, máscara causal, número de cabezas): √d_k mantiene la varianza de q·k en ≈ 1 y evita que el softmax se sature; la máscara causal impide mirar al futuro, que es imprescindible para predecir el siguiente token; varias cabezas permiten fijarse en relaciones distintas (p. ej. el token anterior) con los mismos parámetros que una sola.
4. Mi mayor sorpresa: que mi clase del capítulo 3 reproduzca la atención real de GPT-2 con diferencia 0.0, y que GPT-2 mande casi todo el peso al primer token. También lo silencioso que es el error de `dim=0`.
5. Qué me queda por entender: por qué el primer token hace de «sumidero de atención»; cómo se entrenan de verdad W_q, W_k y W_v; y qué hacen el resto del bloque *transformer* (LayerNorm, conexiones residuales, la red feed-forward).

### Mis ideas previas, revisadas

Vuelve a las seis preguntas del inicio. ¿Cuáles has cambiado y qué te hizo cambiar?

1. **Cambiada.** Pensaba que elegía una palabra; mezcla todos los tokens con pesos que suman 1 (M1).
2. **Cambiada.** No son «más parámetros» sin más: dan a cada token tres papeles, buscar, ser buscado y aportar contenido (M3).
3. **Cambiada.** Sí importa: sin √d_k la varianza crece con d_k y el softmax se satura en un token (M5: máximo 1.0 frente a 0.41).
4. **Cambiada.** Hace falta también al entrenar: se predicen todas las posiciones a la vez y ninguna debe ver su respuesta (M6).
5. **Cambiada.** No: los parámetros dependen de d_in y d_out, no del número de cabezas (M8: 2 360 064 con 12 cabezas).
6. **Cambiada.** No: en `train()` apaga y reescala; en `eval()` no hace nada (M6).
