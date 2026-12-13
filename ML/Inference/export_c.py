"""
Export the final BirdTCN to C for the nRF52805. Writes Firmware/ML/bird_weights.h and Firmware/ML/golden.h.

The integer math here copies Firmware/ML/model.c exactly, so the C code must give the same numbers:
  input:   features normalized like train.py, q = round(x / IN_SCALE), clamp -127..127, padded to x[13][106]
  conv1, 4 x (depthwise, pointwise):
           int8 x int8 summed in int32, + int32 bias, then (sum * m + 2^(shift-1)) >> shift, ReLU, clamp 127
  attention pool + fc: float, from the last map times its scale
Batch norm is folded into the conv weights. Weights: one scale per output channel (largest weight = 127).
Maps: one scale per layer (largest value over 6,000 random train clips = 127).

Run (from the repo root):
  python ML/Inference/export_c.py --features <features folder>/main_1s.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ML" / "Training"))
import train as T                                   # noqa: E402
from model import BirdTCN                           # noqa: E402

CALIB_CLIPS = 6000
OUT = REPO / "Firmware" / "ML"


def fold(seq):
    """conv + batch norm -> one conv with bias."""
    conv, bn = seq[0], seq[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    new = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                    conv.groups, bias=True).to(conv.weight.device)
    new.weight.data = conv.weight.data * s.view(-1, 1, 1)
    new.bias.data = (bn.bias - bn.running_mean * s).data
    return new


def q_weights(w):
    """int8 weights and one scale per output channel."""
    s = w.abs().flatten(1).max(1)[0].clamp_min(1e-12) / 127
    q = torch.round(w / s.view(-1, *[1] * (w.dim() - 1))).clamp(-127, 127)
    return q, s


def multiplier(M):
    """M ~ m / 2^shift with m in [2^29, 2^30): one int32 multiply and one shift on the chip."""
    shift = 29 - np.floor(np.log2(M)).astype(np.int64)
    m = np.round(M * 2.0 ** shift).astype(np.int64)
    assert (shift >= 1).all() and (shift < 63).all() and (m < 2 ** 31).all()
    return m, shift


def requant(acc, m, shift):
    """Same as requantize() in model.c. acc: int64 (N, C, T), m and shift: int64 (C,)."""
    m, shift = m.view(1, -1, 1), shift.view(1, -1, 1)
    return ((acc * m + (1 << (shift - 1))) >> shift).clamp(0, 127)


class Export:
    def __init__(self, model, calib, pct):
        m = model
        self.convs = [fold(m.first)] + [fold(s) for pair in zip(m.dw, m.pw) for s in pair]
        self.dil = [1] + [d for d in (1, 2, 4, 8) for _ in (0, 1)]
        self.attn_w, self.attn_b = m.attn.weight.data.view(-1).float(), float(m.attn.bias.data)
        self.fc_w, self.fc_b = m.fc.weight.data.float(), m.fc.bias.data.float()

        def top(v):                                     # value at percentile pct of |v| (rare extremes get clamped)
            v = v.abs().flatten()
            v = v[torch.randint(len(v), (2_000_000,), device=v.device)]
            return float(torch.quantile(v.float(), pct / 100))

        with torch.no_grad():                           # scales of the input and of every map (float model)
            x = calib.squeeze(1).transpose(1, 2)
            self.s_map = [top(x) / 127]
            for c in self.convs:
                x = F.relu(c(x))
                self.s_map.append(top(x) / 127)

        self.layers = []
        for i, c in enumerate(self.convs):
            q, s_w = q_weights(c.weight.data)
            s_in, s_out = self.s_map[i], self.s_map[i + 1]
            bias = torch.round(c.bias.data / (s_in * s_w)).long()
            mm, sh = multiplier((s_in * s_w / s_out).double().cpu().numpy())
            self.layers.append({"w": q.long(), "b": bias, "m": torch.from_numpy(mm).to(q.device),
                                "shift": torch.from_numpy(sh).to(q.device), "stride": c.stride[0],
                                "pad": c.padding[0], "groups": c.groups, "dil": c.dilation[0]})

    def quant_input(self, x):
        """Normalized features (N, 1, 98, 13) -> int8 codes (N, 13, 98)."""
        return torch.round(x.squeeze(1).transpose(1, 2) / self.s_map[0]).clamp(-127, 127).long()

    def run(self, xq, keep=False):
        """Integer layers exactly like the C code, then the float tail. Returns 8 scores (and every map if keep)."""
        maps, x = [], xq
        for L in self.layers:
            acc = F.conv1d(x.double(), L["w"].double(), None, L["stride"], L["pad"], L["dil"], L["groups"])
            x = requant(acc.round().long() + L["b"].view(1, -1, 1), L["m"], L["shift"])
            maps.append(x)
        xf = x.float() * self.s_map[-1]
        a = torch.softmax(torch.einsum("c,nct->nt", self.attn_w, xf) + self.attn_b, 1)
        v = (xf * a.unsqueeze(1)).sum(2)
        s = v @ self.fc_w.T + self.fc_b
        return (s, maps) if keep else s


def c_array(name, ctype, a, fmt):
    """One static const C array with nested braces, from a numpy array."""
    a = np.asarray(a)

    def rec(x, depth):
        if x.ndim == 1:
            return "{" + ", ".join(fmt(v) for v in x) + "}"
        sep = ",\n" + "    " * (depth + 1)
        return "{\n" + "    " * (depth + 1) + sep.join(rec(v, depth + 1) for v in x) + "\n" + "    " * depth + "}"
    dims = "".join(f"[{d}]" for d in a.shape)
    return f"static const {ctype} {name}{dims} = {rec(a, 0)};\n\n"


def f32(v):
    return f"{float(v):.9g}f"


def i(v):
    return str(int(v))


def write_weights(ex, std, names, path):
    L = [{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in l.items()} for l in ex.layers]
    dw, pw = L[1::2], L[2::2]
    out = ["/* bird_weights.h: final BirdTCN (ML/Model/weights/seed0.pt) for model.c.\n"
           " * Written by ML/Inference/export_c.py. Do not edit by hand: rerun the script.\n"
           " * Classes: " + ", ".join(names) + "\n"
           " * Input on the chip: x = (mfcc - its own mean over the 98 frames) / feat_std, q = round(x / in_scale),\n"
           " * clamp -127..127, stored as x[13][106] (coefficient, 4 zero columns + 98 frames + 4 zero columns). */\n"
           "#ifndef BIRD_WEIGHTS_H\n#define BIRD_WEIGHTS_H\n\n#include <stdint.h>\n\n",
           c_array("feat_std", "float", std, f32),
           f"static const float in_scale = {f32(ex.s_map[0])};\n",
           f"static const float out_scale = {f32(ex.s_map[-1])}; /* block 4 output: real = q * out_scale */\n\n",
           c_array("conv1_w", "int8_t", L[0]["w"], i),
           c_array("conv1_b", "int32_t", L[0]["b"], i),
           c_array("conv1_m", "int32_t", L[0]["m"], i),
           c_array("conv1_shift", "int8_t", L[0]["shift"], i),
           c_array("dw_w", "int8_t", np.stack([l["w"][:, 0, :] for l in dw]), i),
           c_array("dw_b", "int32_t", np.stack([l["b"] for l in dw]), i),
           c_array("dw_m", "int32_t", np.stack([l["m"] for l in dw]), i),
           c_array("dw_shift", "int8_t", np.stack([l["shift"] for l in dw]), i),
           c_array("pw_w", "int8_t", np.stack([l["w"][:, :, 0] for l in pw]), i),
           c_array("pw_b", "int32_t", np.stack([l["b"] for l in pw]), i),
           c_array("pw_m", "int32_t", np.stack([l["m"] for l in pw]), i),
           c_array("pw_shift", "int8_t", np.stack([l["shift"] for l in pw]), i),
           c_array("attn_w", "float", ex.attn_w.cpu().numpy(), f32),
           f"static const float attn_b = {f32(ex.attn_b)};\n\n",
           c_array("fc_w", "float", ex.fc_w.cpu().numpy(), f32),
           c_array("fc_b", "float", ex.fc_b.cpu().numpy(), f32),
           "#endif\n"]
    path.write_text("".join(out), encoding="utf-8")


def write_golden(mfcc, xq, maps, scores, label, path):
    out = ["/* golden.h: one real val clip and what model.c must produce for it (from export_c.py). */\n"
           "#ifndef GOLDEN_H\n#define GOLDEN_H\n\n#include <stdint.h>\n\n",
           f"static const int golden_label = {label};\n\n",
           "/* MFCC from the C MFCC (Q10, as mfcc_stream_frame_raw gives it), [frame][coefficient] */\n",
           c_array("golden_mfcc", "int16_t", mfcc, i),
           c_array("golden_x", "int8_t", xq, i),
           c_array("golden_conv1", "int8_t", maps[0], i),
           c_array("golden_last", "int8_t", maps[-1], i),
           c_array("golden_scores", "float", scores, f32),
           "#endif\n"]
    path.write_text("".join(out), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=REPO / "ML" / "Model" / "weights" / "seed0.pt")
    ap.add_argument("--features", type=Path, default=T.FEATURES)
    ap.add_argument("--pct", type=float, default=99.99, help="percentile of each map that becomes 127")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, names, _, std = T.load(args.features, dev)
    ck = torch.load(args.weights, weights_only=False)
    assert np.allclose(ck["std"], std, rtol=1e-4), "features file does not match the weights (std differs)"
    model = BirdTCN(n_classes=len(names)).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    torch.manual_seed(0)
    calib = data["train"]["x"][torch.randperm(len(data["train"]["x"]), device=dev)[:CALIB_CLIPS]]
    ex = Export(model, calib, args.pct)
    print("map scales:", " ".join(f"{s:.4f}" for s in ex.s_map))

    val, c = data["val"], data["val"]["clean"]
    xv = val["x"][c["idx"]]
    with torch.no_grad():
        pf = T.probs(model, xv)
        pq = torch.cat([F.softmax(ex.run(ex.quant_input(xv[k:k + 512])), 1) for k in range(0, len(xv), 512)])
    _, cmf = T.scores(pf, c["y"], c["group"], len(names))
    _, cmq = T.scores(pq, c["y"], c["group"], len(names))
    agree = float((pf.argmax(1) == pq.argmax(1)).float().mean())
    print(f"val clean 3 s: float {T.per_class_acc(cmf).mean():.3f}  C-exact int8 {T.per_class_acc(cmq).mean():.3f}  "
          f"(1 s top-1 agreement {agree:.3f}; val was in the final training set, so read the gap, not the level)")

    k = int(torch.nonzero((c["y"] == 0) & (pq.argmax(1) == 0))[0])     # first robin clip the int8 model gets right
    xq = ex.quant_input(xv[k:k + 1])
    with torch.no_grad():
        s, maps = ex.run(xq, keep=True)
    write_weights(ex, std, names, OUT / "bird_weights.h")
    d = np.load(args.features, allow_pickle=False)
    raw = d["mfcc"][np.nonzero(d["split"] == "val")[0][int(c["idx"][k])]] * 1024.0    # same clip, before normalizing
    assert np.all(raw == np.round(raw)), "features are not Q10"
    write_golden(raw.astype(np.int16), xq[0].cpu().numpy(), [mp[0].cpu().numpy() for mp in maps], s[0].cpu().numpy(), 0, OUT / "golden.h")
    print(f"wrote {OUT / 'bird_weights.h'} and golden.h; golden clip scores:", " ".join(f"{v:.3f}" for v in s[0]))


if __name__ == "__main__":
    main()
