"""Schritt 4: das neue Netz als ONNX-Datei, wie KlarRaw sie erwartet."""
import argparse
from pathlib import Path

import numpy as np
import torch

from gemeinsam import LAEUFE, netz


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="probe")
    a.add_argument("--stand", type=Path, help="bestimmter Zwischenstand, sonst der letzte")
    a = a.parse_args()
    stand = a.stand or max((LAEUFE / a.name).glob("netz-*.pt"), default=None)
    if stand is None:
        raise SystemExit(f"Kein Zwischenstand in {LAEUFE / a.name}")
    m = netz(stand).eval()
    ziel = stand.with_suffix(".onnx")
    grau = m.art == "greycard"
    x = torch.rand(1, 4, 512, 512) * (20 if grau else 0.3)
    if grau:  # dieselben Namen und freien Größen wie im Original
        frei = {"packed": {2: "h", 3: "w"}, "rgb": {2: "h2", 3: "w2"}}
        torch.onnx.export(m, (x,), str(ziel), input_names=["packed"], output_names=["rgb"], dynamic_axes=frei, opset_version=17, dynamo=False)
    else:
        torch.onnx.export(m, (x,), str(ziel), input_names=["input"], output_names=["output"], opset_version=20, dynamo=False)
    import onnxruntime

    s = onnxruntime.InferenceSession(str(ziel), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        soll = m(x).numpy()
    ist = s.run(None, {s.get_inputs()[0].name: x.numpy()})[0]
    fern = float(np.abs(soll - ist).max() / np.abs(soll).max())
    if ist.shape != (1, 3, 1024, 1024) or not fern < 1e-3:
        raise SystemExit(f"Die ONNX-Datei rechnet anders als das Netz ({fern:.1e})")
    print(f"{ziel}\n{ziel.stat().st_size / 1e6:.0f} MB, Abweichung {fern:.1e}")


if __name__ == "__main__":
    main()
