"""M4 · SelfAttention_v1 y v2 · Raschka §3.4.2 y ejercicio 3.1"""
import torch
from atencion import inputs, SelfAttention_v1, SelfAttention_v2


# ── M4 · bloque 3 de 4 · las dos versiones · §3.4.2 ──
torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in=3, d_out=2)
print("v1:\n", sa_v1(inputs))

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in=3, d_out=2)
print("v2:\n", sa_v2(inputs))

# ¿Por qué salen distintas? Compara cómo guardan los pesos
print("W_query de v1:", tuple(sa_v1.W_query.shape))
print("W_query de v2:", tuple(sa_v2.W_query.weight.shape))

# ── M4 · bloque 4 de 4 · ejercicio 3.1 · §3.4.2 ──
# Copiar los pesos de v2 en v1; nn.Linear guarda la matriz traspuesta: [salida, entrada]
with torch.no_grad():
    sa_v1.W_query.copy_(sa_v2.W_query.weight.T)
    sa_v1.W_key.copy_(sa_v2.W_key.weight.T)
    sa_v1.W_value.copy_(sa_v2.W_value.weight.T)
print("v1 == v2:", torch.allclose(sa_v1(inputs), sa_v2(inputs)))
