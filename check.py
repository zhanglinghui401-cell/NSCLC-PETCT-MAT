import torch
from models import TStage, MODES, BACKBONES, ct_model, CrossAttention3D

torch.set_num_threads(3)
torch.manual_seed(42)
with torch.no_grad():
    x = torch.randn(1, 2, 32, 32, 32)
    for mode in MODES:
        net = TStage(mode).eval()
        y = net(x, x, torch.zeros(1, 3))
        assert y.shape == (1,) and y.isfinite().all()
        del net
    for name in BACKBONES:
        assert ct_model(name).eval()(x[:, :1]).shape == (1,)
    with torch.device("meta"):
        z = torch.empty(1, 2, 64, 128, 128)
        assert TStage().eval()(z, z, torch.empty(1, 3)).shape == (1,)
block = CrossAttention3D()
a, b = torch.randn(2, 1024), torch.randn(2, 1024)
out = block(a, b)


def update(x, y):
    u = block.norm(x) + block.proj(block.qkv(block.norm(y)).chunk(3, -1)[2])
    return u + block.mlp(block.norm(u))


torch.testing.assert_close(out, update(a, b) + update(b, a))
out.sum().backward()
q, k, v = block.qkv.weight.grad.chunk(3)
assert not q.any() and not k.any() and v.any()
print("Four PET/CT models, five CT encoders, full-size shape and S2 checks passed.")
