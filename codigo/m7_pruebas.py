"""M7 · Duelo de sabotaje: mis pruebas · Raschka §3.5"""
import torch
from atencion import inputs, CausalAttention          # la buena: la tuya
from m7_sospechoso import CausalAttention as Sospechosa


def prueba_forma(cls):
    """La salida tiene la forma [b, T, d_out]."""
    torch.manual_seed(0)
    return tuple(cls(4, 4, 6, 0.0)(torch.randn(2, 6, 4)).shape) == (2, 6, 4)


def prueba_sin_nan(cls):
    """Ningún valor de la salida es NaN."""
    torch.manual_seed(0)
    return not torch.isnan(cls(4, 4, 6, 0.0)(torch.randn(2, 6, 4))).any().item()


def ejecutar(prueba):
    for nombre, cls in (("buena", CausalAttention), ("sospechosa", Sospechosa)):
        try:
            r = "pasa" if prueba(cls) else "FALLA"
        except Exception as e:                  # reventar también delata un error
            r = f"REVIENTA ({type(e).__name__})"
        print(f"{prueba.__name__:<28} {nombre:<11} {r}")


def prueba_igual_que_buena(cls):
    """Misma semilla y mismos datos: misma salida que la buena."""
    torch.manual_seed(0)
    x = torch.randn(2, 6, 4)
    torch.manual_seed(1)
    ref = CausalAttention(4, 4, 6, 0.0)(x)
    torch.manual_seed(1)
    return torch.allclose(cls(4, 4, 6, 0.0)(x), ref, atol=1e-6)


def prueba_causal(cls):
    """Cambiar los últimos tokens no cambia la salida de los primeros."""
    torch.manual_seed(0)
    m = cls(4, 4, 6, 0.0)
    x = torch.randn(1, 6, 4)
    y = x.clone()
    y[:, 3:] = torch.randn(1, 3, 4)
    return torch.allclose(m(x)[:, :3], m(y)[:, :3], atol=1e-6)


def prueba_menos_tokens(cls):
    """Funciona con menos tokens que context_length."""
    torch.manual_seed(0)
    return tuple(cls(4, 4, 6, 0.0)(torch.randn(2, 4, 4)).shape) == (2, 4, 4)


def prueba_dropout_train(cls):
    """En .train() con dropout, misma semilla: misma salida que la buena."""
    torch.manual_seed(0)
    x = torch.randn(2, 6, 4)
    torch.manual_seed(1)
    buena = CausalAttention(4, 4, 6, 0.5).train()
    torch.manual_seed(1)
    sosp = cls(4, 4, 6, 0.5).train()
    torch.manual_seed(2)
    ref = buena(x)
    torch.manual_seed(2)
    return torch.allclose(sosp(x), ref, atol=1e-6)


for p in (prueba_forma, prueba_sin_nan, prueba_igual_que_buena, prueba_causal,
          prueba_menos_tokens, prueba_dropout_train):
    ejecutar(p)
