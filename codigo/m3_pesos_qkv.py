"""M3 · Pesos entrenables Q/K/V · Raschka §3.4.1"""
import torch
from atencion import inputs


# ── M3 · bloque 1 de 2 · proyecciones Q, K, V · §3.4.1 ──
x_2 = inputs[1]                 # el segundo token, "journey"
d_in = inputs.shape[1]          # dimensión de entrada: 3
d_out = 2                       # dimensión de salida (en GPT, d_in = d_out)

# 1. Tres matrices de pesos (aquí sin entrenar: requires_grad=False)
torch.manual_seed(123)
W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

# 2. Un mismo token hace tres papeles: consulta, clave y valor
query_2 = x_2 @ W_query
print("query_2:", query_2)

# 3. Claves y valores de todos los tokens
keys = inputs @ W_key
values = inputs @ W_value
print("keys:", tuple(keys.shape), " values:", tuple(values.shape))

# ── M3 · bloque 2 de 2 · puntuaciones, pesos y z(2) · §3.4.1 ──
# 4. ω22: la consulta 2 frente a su propia clave
print("ω22:", query_2.dot(keys[1]).item())

# 5. La consulta 2 frente a todas las claves
attn_scores_2 = query_2 @ keys.T
print("Puntuaciones:", attn_scores_2)

# 6. Escalar por la raíz de d_k y normalizar
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)
print("Pesos:", attn_weights_2)

# 7. Vector de contexto: suma ponderada de los VALORES, no de las entradas
context_vec_2 = attn_weights_2 @ values
print("z(2):", context_vec_2)