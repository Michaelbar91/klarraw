"""Greycard Best (Bayer) in PyTorch. Aufbau und Rauschglättung nach greycard, tools/denoise/model.py
und vst.py, GPL-3.0-or-later.

python greycard.py DATEI.onnx   übernimmt die veröffentlichten Gewichte nach daten/gewichte/greycard.pt"""
import sys

import torch
import torch.nn.functional as F
from torch import nn

BREITEN, KOPF = (96, 96, 192, 384), 96


class Block(nn.Module):
    def __init__(self, ein, aus):
        super().__init__()
        self.c1 = nn.Conv2d(ein, aus, 3, padding=1)
        self.c2 = nn.Conv2d(aus, aus, 3, padding=1)

    def forward(self, x):
        return F.leaky_relu(self.c2(F.leaky_relu(self.c1(x), 0.1)), 0.1)


class Greycard(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc, self.dec = nn.ModuleList(), nn.ModuleList()
        c = 4
        for w in BREITEN:
            self.enc.append(Block(c, w))
            c = w
        for w in reversed(BREITEN[:-1]):
            self.dec.append(Block(c + w, w))
            c = w
        self.head = nn.Conv2d(c, 4 * KOPF, 3, padding=1)
        self.pad = -(KOPF + 1) % 4  # leere Ebenen, damit die Kanalzahl durch 4 teilbar ist
        self.post = nn.Sequential(nn.Conv2d(KOPF + 1 + self.pad, KOPF, 3, padding=1), nn.LeakyReLU(0.1), nn.Conv2d(KOPF, 3, 3, padding=1))

    def forward(self, x):
        mosaik = F.pixel_shuffle(x, 2)
        merk = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i + 1 < len(self.enc):
                merk.append(x)
                x = F.max_pool2d(x, 2)
        for block in self.dec:
            x = block(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), merk.pop()], 1))
        x = F.leaky_relu(F.pixel_shuffle(self.head(x), 2), 0.1)
        leer = mosaik.new_zeros(mosaik.shape[0], self.pad, *mosaik.shape[2:])
        return self.post(torch.cat([x, mosaik, leer], 1))


def _s0(a, b):
    return torch.sqrt(3 / 8 * a * a + b)


def rechne(m, x, ab):
    """Wie KlarRaw: unter Schwarz abschneiden, Rauschen auf überall gleiche Stärke bringen, Netz, zurück.
    ab: n x 2 x 3, Varianz = a * Pegel + b je Farbe."""
    a, b = ab[:, 0, :, None, None], ab[:, 1, :, None, None]
    s = _s0(a, b)
    a4, s4 = a[:, [0, 1, 1, 2]], s[:, [0, 1, 1, 2]]
    x = x.clamp(min=0)
    d = m(2 * x / (torch.sqrt(a4 * x + s4 * s4) + s4))
    return a * d * d / 4 + d * s


def aus_onnx(pfad):
    import onnx
    from onnx import numpy_helper

    return {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in onnx.load(pfad).graph.initializer}


if __name__ == "__main__":
    import numpy as np
    import onnxruntime

    from gemeinsam import GEWICHTE

    m = Greycard().eval()
    m.load_state_dict(aus_onnx(sys.argv[1]))
    x = torch.randn(1, 4, 96, 128) * 5 + 10
    with torch.no_grad():
        soll = m(x).numpy()
    ist = onnxruntime.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"packed": x.numpy()})[0]
    fern = float(np.abs(soll - ist).max() / np.abs(ist).max())
    if not fern < 1e-4:
        raise SystemExit(f"rechnet anders als das Original: {fern:.1e}")
    GEWICHTE.mkdir(parents=True, exist_ok=True)
    torch.save({"ema": m.state_dict(), "art": "greycard"}, GEWICHTE / "greycard.pt")
    print(f"{GEWICHTE / 'greycard.pt'}, Abweichung {fern:.1e}")
