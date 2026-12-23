"""Offline checks for all interventions. No images, downloads or CUDA needed."""
import torch
from ablation import VARIANTS, encode_priors


def probe(x):
    # Simulate a nonzero spatial/CLS response for a blank input.
    return [x + 1, x + 2, x + 3], x[:, :1] + 4, x.mean((2, 3), keepdim=True) + 5


def check():
    r, d = torch.arange(1., 25.).view(2, 3, 2, 2), torch.arange(31., 55.).view(2, 3, 2, 2)
    r0, d0 = r.clone(), d.clone()
    for name in VARIANTS:
        given = encode_priors(probe, r, d, name)
        for side, x, (spatial, mask, cls) in zip(("region", "depth"), (r, d), given):
            if name == "none" or (name in ("region", "depth") and name != side):
                assert all(torch.count_nonzero(t) == 0 for t in [*spatial, mask, cls]), name
                continue
            expected = x.clone()
            if name == "mean_depth" and side == "depth":
                expected[:, 2] = (x[:, 0] + x[:, 1]) / 2
            elif name == "no_ir_" + side:
                expected[:, 0] = 0
                expected[:, 2] = x[:, 1]
            elif name == "no_vis_" + side:
                expected[:, 1] = 0
                expected[:, 2] = x[:, 0]
            fs, m, c = probe(expected)
            assert all(torch.equal(a, b) for a, b in zip([*fs, m, c], [*spatial, mask, cls])), name
        assert torch.equal(r, r0) and torch.equal(d, d0), name
        print("PASS", name)


if __name__ == "__main__":
    check()
