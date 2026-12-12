"""M5 · Auditoría: eje del softmax y escalado · Raschka §3.3–§3.4 (diapositiva 26 de clase)"""
import torch
from atencion import inputs, SelfAttention_v2


# ── M5 · bloque 1 de 2 · softmax por filas o por columnas · §3.3.2 ──
torch.manual_seed(789)
sa = SelfAttention_v2(3, 2)
with torch.no_grad():
    queries, keys = sa.W_query(inputs), sa.W_key(inputs)
    scores = queries @ keys.T / keys.shape[-1]**0.5

# 1. El error: normalizar por columnas (dim=0) en lugar de por filas
bad = torch.softmax(scores, dim=0)
good = torch.softmax(scores, dim=-1)
print("dim=0,  suma por filas:   ", bad.sum(dim=-1))
print("dim=0,  suma por columnas:", bad.sum(dim=0))
print("dim=-1, suma por filas:   ", good.sum(dim=-1))

# ── M5 · bloque 2 de 2 · por qué se divide por √d_k · §3.4.1 ──
# 2. La varianza de q·k crece con d_k (q y k con media 0 y varianza 1)
torch.manual_seed(0)
for d_k in (4, 64, 1024):
    q = torch.randn(10_000, d_k)
    k = torch.randn(10_000, d_k)
    s = (q * k).sum(dim=-1)
    print(f"d_k={d_k:5d}  var(q·k)={s.var():8.1f}  var(q·k/√d_k)={(s / d_k**0.5).var():.2f}")

# 3. Consecuencia: sin escalar, el softmax se satura (casi one-hot)
fila = s[:6]
print("Máximo del softmax sin escalar:", torch.softmax(fila, dim=-1).max().item())
print("Máximo del softmax escalado:   ", torch.softmax(fila / 1024**0.5, dim=-1).max().item())
