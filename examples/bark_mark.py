import traceback
from tinygrad import Tensor, nn

def show(label, t):
    print(label, " ".join(f"{float(v):.7f}" for v in t.reshape(-1).numpy()))

def attempt(label, fn):
    try:
        show(label, fn())
    except Exception as exc:
        print(label, type(exc).__name__, exc)

rows = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [2.0, 3.0]])
pair = Tensor([[1.0, 4.0], [3.0, 2.0]])

show("原乘", rows.transpose(-1, -2) @ rows)
attempt("协方差", lambda: rows.cov())
attempt("相关", lambda: nn.Corrcoef()(rows))
attempt("两批", lambda: pair.cov())
attempt("两相关", lambda: nn.Corrcoef()(pair))

def graded(corr):
    x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [2.0, 3.0]])
    if corr:
        nn.Corrcoef()(x).sum().backward()
    else:
        x.cov().sum().backward()
    return x.grad

try:
    show("协记", graded(False))
except Exception as exc:
    traceback.print_exc()
    print("协记", type(exc).__name__, exc)
try:
    show("关记", graded(True))
except Exception as exc:
    traceback.print_exc()
    print("关记", type(exc).__name__, exc)
