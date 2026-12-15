"""M9 · Tu MultiHeadAttention con los pesos reales de GPT-2 · más allá del cap. 3 (anticipa §5.5)"""
import torch
from transformers import GPT2Model, GPT2TokenizerFast
from atencion import MultiHeadAttention


# ── M9 · bloque 1 de 4 · cargar GPT-2 y mirar sus pesos · más allá del cap. 3 ──
# 1. GPT-2 pequeño (124M) y la frase de ejemplo del libro
tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
gpt2 = GPT2Model.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
ids = torch.tensor([tok.encode("Your journey starts with one step")])
print("IDs:", ids.tolist(), [tok.decode([i]) for i in ids[0]])

# 2. ¿Cómo guarda GPT-2 la atención de la capa 0?
capa0 = gpt2.h[0].attn
print("c_attn:", tuple(capa0.c_attn.weight.shape), " c_proj:", tuple(capa0.c_proj.weight.shape))

# ── M9 · bloque 2 de 4 · copiar los pesos en tu clase ──
# 3. c_attn junta Q, K y V en una matriz y la guarda como [entrada, salida]
mha = MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12, qkv_bias=True).eval()
W_q, W_k, W_v = capa0.c_attn.weight.split(768, dim=1)
b_q, b_k, b_v = capa0.c_attn.bias.split(768)
with torch.no_grad():
    for lineal, W, b in ((mha.W_query, W_q, b_q),
                         (mha.W_key, W_k, b_k),
                         (mha.W_value, W_v, b_v)):
        lineal.weight.copy_(W.T)       # nn.Linear guarda [salida, entrada]
        lineal.bias.copy_(b)
    mha.out_proj.weight.copy_(capa0.c_proj.weight.T)
    mha.out_proj.bias.copy_(capa0.c_proj.bias)
print("Parámetros de tu MHA:", sum(p.numel() for p in mha.parameters()))


# ── M9 · bloque 3 de 4 · comparar con GPT-2 (hito) ──
# 4. Capturar, dentro de una pasada completa, lo que entra y sale de la atención de la capa 0
capturado = {}
gpt2.h[0].ln_1.register_forward_hook(lambda m, i, o: capturado.update(entrada=o))
capa0.register_forward_hook(lambda m, i, o: capturado.update(salida=o[0]))
with torch.no_grad():
    gpt2(ids)
    mia = mha(capturado["entrada"])
print("Forma:", tuple(mia.shape))
print("Diferencia máxima:", (mia - capturado["salida"]).abs().max().item())
print("¿Iguales? (atol=1e-5):", torch.allclose(mia, capturado["salida"], atol=1e-5))


# ── M9 · bloque 4 de 4 · mirar dentro de GPT-2 ──
# 5. Pesos de atención de las 12 capas
with torch.no_grad():
    A = torch.stack(gpt2(ids, output_attentions=True).attentions)[:, 0]   # [capas, cabezas, T, T]
print("Forma:", tuple(A.shape))
print("Cada fila suma 1:", torch.allclose(A.sum(-1), torch.ones(A.shape[:-1]), atol=1e-6))
print("Máximo del triángulo superior:", A.triu(diagonal=1).abs().max().item())

# 6. Peso medio que va al PRIMER token (sin contar la fila 0), por capa
print("Peso al primer token:", A[:, :, 1:, 0].mean(dim=(1, 2)))

# 7. ¿Qué cabeza mira casi siempre al token anterior?
T = A.shape[-1]
prev = A[:, :, torch.arange(1, T), torch.arange(T - 1)].mean(-1)       # [capas, cabezas]
capa, cabeza = divmod(prev.argmax().item(), A.shape[1])
print(f"Cabeza de token anterior: capa {capa}, cabeza {cabeza} ({prev.max():.4f})")
