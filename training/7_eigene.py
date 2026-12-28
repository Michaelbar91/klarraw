"""Eigene Bilder fürs Training begutachten: 7_eigene.py ORDNER AUSGABE

Misst an der auf ein Drittel verkleinerten Fassung, denn nur die wird trainiert. Die Schärfe wird mit
den schon vorhandenen Trainingsbildern verglichen: 50 heißt schärfer als die Hälfte davon."""
import collections
import concurrent.futures as cf
import importlib
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gemeinsam import KLEIN, WEISS

vor = importlib.import_module("2_vorbereiten")
K = 32  # Kachel, in Pixeln der verkleinerten Fassung


def kacheln(g):
    h, w = (n // K * K for n in g.shape)
    return g[:h, :w].reshape(h // K, K, w // K, K).transpose(0, 2, 1, 3)


def schaerfe(g):
    """Feinste gegen etwas gröbere Zeichnung, in den Kacheln mit der meisten. -> (Wert, beste Kachel)"""
    s = np.sqrt(np.clip(g, 0, 1))
    fein = np.abs(s[1:-1, 1:-1] * 4 - s[:-2, 1:-1] - s[2:, 1:-1] - s[1:-1, :-2] - s[1:-1, 2:])
    t = kacheln(fein).mean((2, 3))
    n = max(t.size // 50, 4)  # das schärfste Fünfzigstel: ein scharfes Auge genügt
    y, x = np.unravel_index(t.argmax(), t.shape)
    return 100 * float(np.sort(t.ravel())[-n:].mean()), (int(y) * K, int(x) * K)


def farbe(rgb, wb):
    v = np.clip(rgb * wb, 0, 1)
    return v / max(float(np.quantile(v[..., 1], 0.98)), 0.02) * 0.85


def bild(v, breite):
    b = Image.fromarray((np.clip(v, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    return b.resize((breite, max(1, b.height * breite // b.width)), Image.LANCZOS)


def ansehen(p):
    try:
        mosaik, wb, iso = vor.lies(p)
        rgb, aus = vor.verkleinert(mosaik)
        g = rgb[..., 1]
        wert, (y, x) = schaerfe(g)
        y, x = (min(max(a - 90, 0), n - 214) for a, n in zip((y, x), g.shape))
        klein = farbe(rgb, wb)
        hell = float(np.median(g))
        # kleine ausgebrannte Punkte in dunkler Umgebung, wie im Hundeauge
        a, m = kacheln(aus.astype(np.float32)).mean((2, 3)), np.median(kacheln(g), (2, 3))
        punkte = int(((a > 0) & (a < 0.1) & (m < 0.15)).sum())
        h, w = (n // 24 for n in g.shape)
        fp = np.sqrt(np.clip(g[: h * 24, : w * 24].reshape(24, h, 24, w).mean((1, 3)), 0, 1))
        return dict(p=p, iso=iso, scharf=wert, hell=hell, aus=float(aus.mean()), punkte=punkte, fp=fp, breit=mosaik.shape,
                    klein=bild(klein, 320), nah=bild(klein[y : y + 214, x : x + 214], 214))  # fmt: skip
    except Exception as e:  # ein unlesbares Bild soll die anderen nicht aufhalten
        return dict(p=p, fehler=f"{type(e).__name__}: {e}")


def alt(p):
    return schaerfe(np.load(p, mmap_mode="r")[..., 1].astype(np.float32) / WEISS)[0]


def main():
    quelle, ziel = Path(sys.argv[1]), Path(sys.argv[2])
    ziel.mkdir(parents=True, exist_ok=True)
    alle = sorted(p for p in quelle.rglob("*") if p.is_file())
    print(len(alle), "Dateien:", dict(collections.Counter(p.suffix.lower() for p in alle)))
    raws = [p for p in alle if p.suffix.lower() in vor.ENDUNGEN]
    bisher = sorted(p for p in KLEIN.glob("*.npy") if not p.name.endswith((".wb.npy", ".teil.npy")))[::5]
    with cf.ProcessPoolExecutor(min(8, os.cpu_count() or 1), multiprocessing.get_context("spawn")) as pool:
        mass = np.sort(list(pool.map(alt, bisher)))
        b = list(pool.map(ansehen, raws))
    print("Schärfe der bisherigen Trainingsbilder (10, 50, 90 %):", np.quantile(mass, (0.1, 0.5, 0.9)).round(2))
    gut = [e for e in b if "fehler" not in e]
    for e in b:
        if "fehler" in e:
            print("  NICHT LESBAR", e["p"].relative_to(quelle), e["fehler"])
    print("\n Nr  ISO  Schärfe(Rang)  Helligkeit  ausgebrannt  Lichtpunkte  Datei")
    je = collections.defaultdict(list)
    for i, e in enumerate(gut, 1):
        rang = 100 * float((mass < e["scharf"]).mean())
        hinweis = []
        if e["iso"] > 400:
            hinweis.append("ISO ZU HOCH")
        if rang < 10:
            hinweis.append("WEICH")
        if e["hell"] < 0.01:
            hinweis.append("DUNKEL")
        for j, o in enumerate(gut[: i - 1], 1):
            if o["fp"].shape == e["fp"].shape and np.corrcoef(o["fp"].ravel(), e["fp"].ravel())[0, 1] > 0.97:
                hinweis.append(f"fast wie {j}")
                break
        e["hinweis"] = hinweis
        je[e["p"].parent.relative_to(quelle)].append(e)
        print(f"{i:3d} {e['iso']:5.0f}  {e['scharf']:6.2f} ({rang:3.0f})  {e['hell']:9.4f}  {100 * e['aus']:9.3f} %  {e['punkte']:6d}       {e['p'].relative_to(quelle)}  {e['breit'][1]}x{e['breit'][0]}  {', '.join(hinweis)}")
    print("\nOrdner: Bilder, davon ohne Hinweis")
    for o, es in je.items():
        print(f"  {o}: {len(es)}, {sum(not e['hinweis'] for e in es)}")
    schrift = ImageFont.load_default(18)
    for s in range(0, len(gut), 24):
        teil = gut[s : s + 24]
        reihen = (len(teil) + 2) // 3
        tafel = Image.new("RGB", (3 * 545, reihen * 242), "white")
        z = ImageDraw.Draw(tafel)
        for k, e in enumerate(teil):
            x, y = k % 3 * 545, k // 3 * 242
            z.text((x + 4, y + 2), f"{s + k + 1}  ISO {e['iso']:.0f}  {' '.join(e['hinweis'])}".encode("ascii", "replace").decode(), "black", schrift)
            t = e["klein"]
            t.thumbnail((320, 214))
            tafel.paste(t, (x, y + 25))
            tafel.paste(e["nah"].crop((0, 0, 214, 214)), (x + 324, y + 25))
        tafel.save(ziel / f"tafel{s // 24 + 1:02d}.jpg", quality=88)
    print(f"\n{(len(gut) + 23) // 24} Übersichten in {ziel}: links das ganze Bild, rechts seine schärfste Stelle")


if __name__ == "__main__":
    main()
