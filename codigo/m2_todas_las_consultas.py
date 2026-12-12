"""M2 · Todas las consultas a la vez · Raschka §3.3.2"""
import torch
from atencion import inputs


# ── M2 · bloque 1 de 2 · todas las puntuaciones · §3.3.2 ──
# 1. Bucle doble: la puntuación de cada pareja (i, j)
n = inputs.shape[0]
attn_scores = torch.empty(n, n)
for i, x_i in enumerate(inputs):
    for j, x_j in enumerate(inputs):
        attn_scores[i, j] = torch.dot(x_i, x_j)

# 2. Lo mismo con un solo producto matricial
attn_scores_mat = inputs @ inputs.T
print("Puntuaciones:\n", attn_scores_mat)
print("Bucle == producto matricial:", torch.allclose(attn_scores, attn_scores_mat))

# ── M2 · bloque 2 de 2 · pesos y vectores de contexto · §3.3.2 ──
# 3. Normalizar cada fila; dim=-1 es la última dimensión (las columnas de una fila)
attn_weights = torch.softmax(attn_scores_mat, dim=-1)
print("Pesos:\n", attn_weights)
print("Suma de cada fila:", attn_weights.sum(dim=-1))

# 4. Todos los vectores de contexto de una vez
all_context_vecs = attn_weights @ inputs
print("Vectores de contexto:\n", all_context_vecs)
print("Fila 2:", all_context_vecs[1])