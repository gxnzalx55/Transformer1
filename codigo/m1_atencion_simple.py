import torch
from atencion import inputs

# ── M1 · bloque 2 de 4 · puntuaciones de una consulta · §3.3.1 ──
# 1. La consulta es el segundo token, "journey"
query = inputs[1]

# 2. Puntuación de atención: producto escalar de la consulta con cada token
attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i, query)
print("Puntuaciones ω2:", attn_scores_2)
print("De mayor a menor:", attn_scores_2.argsort(descending=True).tolist())

# ── M1 · bloque 3 de 4 · normalizar de tres maneras · §3.3.1 ──
# 3. Dividir por la suma, softmax a mano y torch.softmax
w_suma = attn_scores_2 / attn_scores_2.sum()

def softmax_naive(x):
    return torch.exp(x) / torch.exp(x).sum(dim=0)

w_naive = softmax_naive(attn_scores_2)
attn_weights_2 = torch.softmax(attn_scores_2, dim=0)
print("Dividir por la suma:", w_suma, " suma:", w_suma.sum().item())
print("softmax a mano:     ", w_naive)
print("torch.softmax:      ", attn_weights_2, " suma:", attn_weights_2.sum().item())

# ── M1 · bloque 4 de 4 · vector de contexto z(2) · §3.3.1 ──
# 4. Suma de todos los tokens, cada uno multiplicado por su peso
context_vec_2 = torch.zeros(query.shape)
for i, x_i in enumerate(inputs):
    context_vec_2 += attn_weights_2[i] * x_i
print("z(2):", context_vec_2)
print("Igual con un producto matricial:", torch.allclose(context_vec_2, attn_weights_2 @ inputs))