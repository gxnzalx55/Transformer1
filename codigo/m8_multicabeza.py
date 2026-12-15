"""M8 · Atención multicabeza · Raschka §3.6 y ejercicios 3.2 y 3.3"""
import torch
from atencion import inputs, MultiHeadAttentionWrapper


# ── M8 · bloque 2 de 5 · el envoltorio y el ejercicio 3.2 · §3.6.1 ──
batch = torch.stack((inputs, inputs))
torch.manual_seed(123)
mha_w = MultiHeadAttentionWrapper(3, 2, batch.shape[1], 0.0, num_heads=2)
out = mha_w(batch)
print("Envoltorio, forma:", tuple(out.shape))
print("Primera fila:", out[0, 0])

# Ejercicio 3.2: salida de 2 dimensiones sin cambiar num_heads=2
torch.manual_seed(123)
mha_w2 = MultiHeadAttentionWrapper(3, 1, batch.shape[1], 0.0, num_heads=2)
print("Ejercicio 3.2, forma:", tuple(mha_w2(batch).shape))


# ── M8 · bloque 5 de 5 · MHA eficiente, strides y ejercicio 3.3 · §3.6.2 ──
from atencion import MultiHeadAttention
torch.manual_seed(123)
mha = MultiHeadAttention(3, 2, batch.shape[1], 0.0, num_heads=2)
print("MHA, forma:", tuple(mha(batch).shape), " primera fila:", mha(batch)[0, 0])

# Por qué hace falta .contiguous(): transpose solo cambia los strides
o = torch.randn(1, 2, 3, 4)          # [b, cabezas, T, d_cabeza]
t = o.transpose(1, 2)                # [b, T, cabezas, d_cabeza]
print("strides:", o.stride(), "->", t.stride(), " contiguo:", t.is_contiguous())
try:
    t.view(1, 3, 8)
except RuntimeError as e:
    print("view falla:", str(e)[:50], "...")
print("Con .contiguous():", tuple(t.contiguous().view(1, 3, 8).shape))

# Ejercicio 3.3: la atención de GPT-2 pequeño
gpt2_mha = MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12)
print("head_dim:", gpt2_mha.head_dim, " parámetros:", sum(p.numel() for p in gpt2_mha.parameters()))
