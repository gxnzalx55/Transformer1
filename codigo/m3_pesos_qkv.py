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
