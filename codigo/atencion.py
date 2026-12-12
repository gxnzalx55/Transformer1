import torch
import torch.nn as nn


# ── M1 · bloque 1 de 4 · datos de ejemplo · §3.3 ──
# Frase de ejemplo del libro: 6 tokens con embeddings de 3 dimensiones
inputs = torch.tensor(
    [[0.43, 0.15, 0.89],  # Your     (x^1)
     [0.55, 0.87, 0.66],  # journey  (x^2)
     [0.57, 0.85, 0.64],  # starts   (x^3)
     [0.22, 0.58, 0.33],  # with     (x^4)
     [0.77, 0.25, 0.10],  # one      (x^5)
     [0.05, 0.80, 0.55]]  # step     (x^6)
)

# ── M4 · bloque 1 de 4 · SelfAttention_v1 · §3.4.2 ──
class SelfAttention_v1(nn.Module):
    """Pesos como nn.Parameter iniciados con torch.rand (uniforme en [0, 1))."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):                      # x: [T, d_in]
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        attn_scores = queries @ keys.T         # [T, T]
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        return attn_weights @ values           # [T, d_out]

# ── M4 · bloque 2 de 4 · SelfAttention_v2 · §3.4.2 ──
class SelfAttention_v2(nn.Module):
    """Igual que v1, pero con nn.Linear: inicialización de Kaiming y sesgo opcional."""

    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):                      # x: [T, d_in]
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.T         # [T, T]
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        return attn_weights @ values           # [T, d_out]

# ── M6 · bloque 4 de 5 · CausalAttention · §3.5.3 ──
class CausalAttention(nn.Module):
    """Atención causal con dropout, para lotes [b, T, d_in]."""

    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        # Buffer: viaja con el modelo (.to(device), state_dict) pero no se entrena
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):                      # x: [b, T, d_in]
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        attn_scores = queries @ keys.transpose(1, 2)       # [b, T, T]; .T no sirve en 3D
        # masked_fill_ con guion bajo: modifica attn_scores en el sitio
        attn_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values                       # [b, T, d_out]