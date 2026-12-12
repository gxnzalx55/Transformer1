"""Comprueba que tu entorno reproduce las misiones M1–M9 de la Unidad 5.

Versión sin IA (Agente-Tutor-Humano). Usa una copia propia del código de referencia, no tu
`codigo/`, así que sirve antes de empezar. Solo imprime OK / FALLO / OMITIDO por misión, nunca los
valores esperados, así que no destripa las predicciones. Uso, desde la carpeta Agente-Tutor-Humano:
    uv run herramientas/comprobar_entorno.py
    uv run --project entornos/macos-intel herramientas/comprobar_entorno.py   # Mac Intel
"""
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _cargar import modulo  # noqa: E402

sys.modules["atencion"] = modulo("atencion")   # referencia, no tu codigo/atencion.py
resultados = []


def comprobar(nombre, fn):
    try:
        estado, nota = fn()
    except ImportError as e:
        estado, nota = "OMITIDO", f"falta el paquete: {e.name}"
    except Exception as e:  # informar y seguir
        estado, nota = "FALLO", f"{type(e).__name__}: {e}"
    resultados.append(estado)
    print(f"{nombre:<46} {estado}" + (f"  ({nota})" if nota else ""))


def cerca(t, valores, atol=1e-4):
    import torch
    return torch.allclose(t.detach().flatten()[: len(valores)], torch.tensor(valores), atol=atol)


def ok(condicion):
    return ("OK" if condicion else "FALLO"), ""


def m1():
    import torch
    from atencion import inputs
    w = torch.softmax(inputs @ inputs[1], dim=0)
    return ok(cerca(inputs @ inputs[1], [0.9544, 1.4950, 1.4754]) and cerca(w @ inputs, [0.4419, 0.6515, 0.5683]))


def m2():
    import torch
    from atencion import inputs
    z = torch.softmax(inputs @ inputs.T, dim=-1) @ inputs
    return ok(cerca(z[1], [0.4419, 0.6515, 0.5683]))


def m3():
    import torch
    from atencion import inputs
    torch.manual_seed(123)
    Wq, Wk, Wv = (torch.rand(3, 2) for _ in range(3))
    q, k, v = inputs[1] @ Wq, inputs @ Wk, inputs @ Wv
    z = torch.softmax(q @ k.T / 2**0.5, dim=-1) @ v
    return ok(cerca(q, [0.4306, 1.4551]) and cerca(z, [0.3061, 0.8210]))


def m4():
    import torch
    from atencion import inputs, SelfAttention_v2
    torch.manual_seed(789)
    return ok(cerca(SelfAttention_v2(3, 2)(inputs)[0], [-0.0739, 0.0713]))


def m5():
    import torch
    from atencion import inputs, SelfAttention_v2
    torch.manual_seed(789)
    sa = SelfAttention_v2(3, 2)
    s = sa.W_query(inputs) @ sa.W_key(inputs).T / 2**0.5
    return ok(cerca(torch.softmax(s, dim=0).sum(dim=-1), [0.9732, 1.0347, 1.0331]))


def m6():
    import torch
    from atencion import inputs, CausalAttention
    batch = torch.stack((inputs, inputs))
    torch.manual_seed(123)
    out = CausalAttention(3, 2, 6, 0.0)(batch)
    d = torch.nn.Dropout(0.5)
    sobreviven = d(torch.ones(6, 6))
    return ok(tuple(out.shape) == (2, 6, 2) and cerca(out[0, 0], [-0.4519, 0.2216])
              and set(sobreviven.unique().tolist()) <= {0.0, 2.0})


def m7():
    s = modulo("duelo")
    detectados = [any(s.ejecutar(s.con_error(l), p) != "✓" for p in s.PRUEBAS) for l in s.ERRORES]
    limpio = all(s.ejecutar(s.atencion.CausalAttention, p) == "✓" for p in s.PRUEBAS)
    return ok(limpio and all(detectados))


def m8():
    import torch
    from atencion import inputs, MultiHeadAttention
    batch = torch.stack((inputs, inputs))
    torch.manual_seed(123)
    out = MultiHeadAttention(3, 2, 6, 0.0, num_heads=2)(batch)
    n = sum(p.numel() for p in MultiHeadAttention(768, 768, 1024, 0.0, num_heads=12).parameters())
    return ok(cerca(out[0, 0], [0.3190, 0.4858]) and n == 2_360_064)


def m9():
    import torch
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache("openai-community/gpt2", "model.safetensors"), str):
        return "OMITIDO", "GPT-2 sin descargar (548 MB); se descarga en el bloque 1 de M9"
    from transformers import GPT2Model, GPT2TokenizerFast
    from atencion import MultiHeadAttention
    tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")
    g = GPT2Model.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
    ids = torch.tensor([tok.encode("Your journey starts with one step")])
    c = g.h[0].attn
    m = MultiHeadAttention(768, 768, 1024, 0.0, 12, qkv_bias=True).eval()
    cap = {}
    g.h[0].ln_1.register_forward_hook(lambda mod, i, o: cap.update(a=o))
    c.register_forward_hook(lambda mod, i, o: cap.update(o=o[0]))
    with torch.no_grad():
        for lin, W, b in zip((m.W_query, m.W_key, m.W_value), c.c_attn.weight.split(768, 1), c.c_attn.bias.split(768)):
            lin.weight.copy_(W.T)
            lin.bias.copy_(b)
        m.out_proj.weight.copy_(c.c_proj.weight.T)
        m.out_proj.bias.copy_(c.c_proj.bias)
        g(ids)
        return ok(torch.allclose(m(cap["a"]), cap["o"], atol=1e-5))


if __name__ == "__main__":
    print(f"Python {platform.python_version()} · {platform.system()} {platform.machine()}")
    try:
        import torch
        print(f"torch {torch.__version__}")
    except ImportError:
        print("torch no está instalado: ejecuta `uv sync --frozen` (o el entorno de Mac Intel)")
    comprobar("M1 · atención simplificada", m1)
    comprobar("M2 · todas las consultas", m2)
    comprobar("M3 · pesos Q/K/V", m3)
    comprobar("M4 · SelfAttention_v2", m4)
    comprobar("M5 · auditoría del eje del softmax", m5)
    comprobar("M6 · CausalAttention y dropout", m6)
    comprobar("M7 · las pruebas detectan los 7 errores", m7)
    comprobar("M8 · MultiHeadAttention", m8)
    comprobar("M9 · GPT-2 real", m9)
    print("\nTodo bien." if "FALLO" not in resultados else
          "\nHay algún FALLO: avisa al docente e indica tu sistema operativo.")
