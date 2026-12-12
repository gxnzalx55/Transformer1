"""M6 · Máscara causal + dropout → CausalAttention · Raschka §3.5"""
import torch
import torch.nn as nn
from atencion import inputs, SelfAttention_v2


# ── M6 · bloque 1 de 5 · la máscara de dos maneras · §3.5.1 ──
torch.manual_seed(789)
sa = SelfAttention_v2(3, 2)
with torch.no_grad():
    queries, keys = sa.W_query(inputs), sa.W_key(inputs)
attn_scores = queries @ keys.T
T = attn_scores.shape[0]

# 1. Forma A: softmax, poner a 0 el futuro y renormalizar cada fila
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
masked_simple = attn_weights * torch.tril(torch.ones(T, T))
masked_simple_norm = masked_simple / masked_simple.sum(dim=-1, keepdim=True)

# 2. Forma B: -inf en el futuro ANTES del softmax
mask = torch.triu(torch.ones(T, T), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
attn_weights_causal = torch.softmax(masked / keys.shape[-1]**0.5, dim=-1)
print("Fila 2:", attn_weights_causal[1])
print("Forma A == forma B:", torch.allclose(masked_simple_norm, attn_weights_causal))

# ── M6 · bloque 2 de 5 · dos trampas de la máscara · §3.5.1 ──
# 3. masked_fill devuelve un tensor NUEVO: si no lo guardas, no cambia nada
s = attn_scores.clone()
s.masked_fill(mask.bool(), -torch.inf)
print("Sin reasignar, s[0, 1] =", s[0, 1].item())
s = s.masked_fill(mask.bool(), -torch.inf)
print("Reasignando,   s[0, 1] =", s[0, 1].item())

# 4. Con diagonal=0 también se tapa la diagonal: la fila 1 se queda sin nada
mask0 = torch.triu(torch.ones(T, T), diagonal=0)
s0 = attn_scores.masked_fill(mask0.bool(), -torch.inf)
print("Fila 1 con diagonal=0:", torch.softmax(s0, dim=-1)[0])

# ── M6 · bloque 3 de 5 · dropout · §3.5.2 ──
# 5. Al entrenar, apaga elementos al azar y reescala los que quedan
torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5)
ejemplo = torch.ones(6, 6)
salida = dropout(ejemplo)
print("Fila 1 tras dropout:", salida[0])
print("Fracción de ceros:", (salida == 0).float().mean().item())
print("Valores que sobreviven:", salida[salida != 0].unique())
dropout.eval()
print("En eval() no cambia nada:", torch.equal(dropout(ejemplo), ejemplo))


# ── M6 · bloque 5 de 5 · CausalAttention con un lote · §3.5.3 ──
# 6. Un lote de dos frases iguales: [2, 6, 3]
from atencion import CausalAttention
batch = torch.stack((inputs, inputs))
torch.manual_seed(123)
ca = CausalAttention(3, 2, batch.shape[1], 0.0)
context_vecs = ca(batch)
print("Forma:", tuple(context_vecs.shape))
print("Primera fila:", context_vecs[0, 0])
print("Parámetros:", [n for n, _ in ca.named_parameters()])
print("state_dict:", list(ca.state_dict()))
