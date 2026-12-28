"""Schritt 2: aus sauberen RAWs perfekte Vorlagen machen, aus verrauschten Ausschnitte.

Ein Sensor misst je Pixel nur eine Farbe, der Rest wird geschätzt; genau dabei entstehen Farbsäume.
Auf ein Drittel verkleinert liegen für jeden Pixel echte Messwerte aller drei Farben vor. Jede
Farbe wird um denselben Punkt gemittelt, sonst brächte schon die Vorlage einen Saum mit."""
import argparse
import concurrent.futures as cf
import io
import multiprocessing
import os
from pathlib import Path

import numpy as np
import rawpy

from gemeinsam import ECHT, KLEIN, ROH, WEISS

FAKTOR, SIGMA = 3, 1.2
ENDUNGEN = {".arw", ".nef", ".cr2", ".cr3", ".dng", ".srw", ".orf", ".rw2", ".raf", ".pef"}


class XTrans(ValueError):
    """Fujifilm: ein Muster aus 6x6 statt 2x2 Pixeln."""


def lies(pfad):
    with rawpy.imread(io.BytesIO(Path(pfad).read_bytes())) as r:
        muster = r.raw_pattern
        if muster is not None and muster.shape == (6, 6):
            raise XTrans
        if r.raw_type != rawpy.RawType.Flat or muster is None or muster.shape != (2, 2):
            raise ValueError("kein Bayer-RAW")
        farbe = np.array(["RGB".index(chr(c)) for c in r.color_desc])[r.raw_colors_visible[:2, :2]]
        lage = [(y, x) for y in (0, 1) for x in (0, 1) if farbe[y, x] == 0 and farbe[1 - y, 1 - x] == 2]
        if len(lage) != 1:
            raise ValueError("unbekannte Farbanordnung")
        y, x = lage[0]
        schwarz = np.asarray(r.black_level_per_channel, np.float32)[r.raw_colors_visible[:2, :2]]
        v = r.raw_image_visible.astype(np.float32)
        for i in (0, 1):
            for j in (0, 1):
                v[i::2, j::2] = (v[i::2, j::2] - schwarz[i, j]) / (r.white_level - schwarz[i, j])
        wb = np.asarray(r.camera_whitebalance[:3], np.float64)
        if not (wb > 0).all():
            wb = np.asarray(r.daylight_whitebalance[:3], np.float64)
        iso = float(r.other.iso_speed or 0)
    v = v[y:, x:]
    return v[: v.shape[0] // 2 * 2, : v.shape[1] // 2 * 2], (wb / wb[1]).astype(np.float32), iso


def _mittel(n, start, k):
    """Gewichte 1-D: Ziele x Messpunkte dieser Farbe, um den Mittelpunkt jedes Zielpixels."""
    ziele = np.arange(4, n - 4 - FAKTOR, FAKTOR) + (FAKTOR - 1) / 2
    erste = ((np.ceil((ziele - 4.5 - start) / 2)).astype(int)) * 2 + start
    lage = erste[:, None] + 2 * np.arange(k)
    w = np.exp(-((lage - ziele[:, None]) ** 2) / 2 / SIGMA**2)
    return np.clip(lage, 0, n - 1), (w / w.sum(1, keepdims=True)).astype(np.float32)


def verkleinert(v):
    """RGGB-Mosaik -> RGB auf 1/3; dazu, wo im Original etwas ausgebrannt war."""

    def zieh(feld, y, x):
        iy, wy = _mittel(v.shape[0], y, 5)
        ix, wx = _mittel(v.shape[1], x, 5)
        z = sum(feld[iy[:, i]] * wy[:, i, None] for i in range(5))
        return sum(z[:, ix[:, i]] * wx[:, i] for i in range(5))

    voll = (v > 0.93).astype(np.float32)
    rgb = np.stack([zieh(v, 0, 0), (zieh(v, 0, 1) + zieh(v, 1, 0)) / 2, zieh(v, 1, 1)], -1)
    aus = np.maximum.reduce([zieh(voll, y, x) for y in (0, 1) for x in (0, 1)]) > 0.002
    return rgb, aus


def lies_xtrans(pfad):
    with rawpy.imread(io.BytesIO(Path(pfad).read_bytes())) as r:
        kanal = np.array(r.raw_colors_visible[:6, :6])
        farbe = np.array(["RGB".index(chr(c)) for c in r.color_desc])[kanal]
        schwarz = np.asarray(r.black_level_per_channel, np.float32)[kanal]
        v = r.raw_image_visible.astype(np.float32)
        h, w = (n // 6 * 6 for n in v.shape)
        v = v[:h, :w]
        for i in range(6):
            for j in range(6):
                v[i::6, j::6] = (v[i::6, j::6] - schwarz[i, j]) / (r.white_level - schwarz[i, j])
        wb = np.asarray(r.camera_whitebalance[:3], np.float64)
        iso = float(r.other.iso_speed or 0)
    return v, farbe, (wb / wb[1]).astype(np.float32), iso


def verkleinert_xtrans(v, farbe):
    """Wie verkleinert(). Die Farben liegen hier unregelmäßig: Die Gewichte sind so gewählt, dass
    jede Farbe genau um den Mittelpunkt des Zielpixels gemittelt wird, sonst gäbe es Säume."""
    h, w = v.shape
    zh, zw = (h - 12) // 6, (w - 12) // 6
    rgb = np.empty((2 * zh, 2 * zw, 3), np.float32)
    aus = np.zeros((2 * zh, 2 * zw), bool)
    voll = v > 0.93
    dy, dx = (t.ravel() for t in np.mgrid[-4:5, -4:5])
    for a in (0, 1):
        for b in (0, 1):
            y, x = 6 + 3 * a + 1, 6 + 3 * b + 1
            hier = farbe[(y + dy) % 6, (x + dx) % 6]
            for c in range(3):
                m = hier == c
                p = np.stack([np.ones(m.sum()), dy[m], dx[m]])
                g = np.exp(-(dy[m] ** 2 + dx[m] ** 2) / 2 / SIGMA**2)
                gew = g * (np.linalg.solve((p * g) @ p.T, [1, 0, 0]) @ p)
                rgb[a::2, b::2, c] = sum(np.float32(q) * v[y + i :: 6, x + j :: 6][:zh, :zw] for q, i, j in zip(gew, dy[m], dx[m]))
            for i, j in zip(dy, dx):
                if abs(i) <= 2 and abs(j) <= 2:
                    aus[a::2, b::2] |= voll[y + i :: 6, x + j :: 6][:zh, :zw]
    return rgb, aus


def sauber(pfad, name):
    ziel = KLEIN / f"{name}.npy"
    if ziel.exists():
        return "schon da"
    try:
        v, wb, iso = lies(pfad)
        rgb, aus = verkleinert(v) if iso <= 400 else (None, None)
    except XTrans:
        v, muster, wb, iso = lies_xtrans(pfad)
        rgb, aus = verkleinert_xtrans(v, muster) if iso <= 400 else (None, None)
    if iso > 400:
        return f"ISO {iso:.0f} zu hoch, ausgelassen"
    bild = np.clip(rgb * WEISS + 0.5, 0, 65000).astype(np.uint16)
    bild[aus] = 65535
    np.save(ziel.with_suffix(".wb.npy"), wb)
    np.save(ziel.with_suffix(".teil.npy"), bild)
    os.replace(ziel.with_suffix(".teil.npy"), ziel)
    return "ok"


def echt(pfad, name, menge=12, seite=512):
    """Echte verrauschte Ausschnitte, und dieselben aus der sauberen Aufnahme, wenn es sie gibt."""
    ziel = ECHT / f"{name}.npz"
    if ziel.exists():
        return "schon da"
    v, wb, iso = lies(pfad)
    vorlage = sorted((pfad.parent / "gt").glob("*.ARW"))
    g = lies(vorlage[0])[0] if vorlage else None
    if g is None or g.shape != v.shape:
        return "keine passende saubere Aufnahme"
    rng = np.random.default_rng(len(name) + int(iso))
    ys = rng.integers(0, (v.shape[0] - seite) // 2, menge) * 2
    xs = rng.integers(0, (v.shape[1] - seite) // 2, menge) * 2
    schnitt = lambda b: np.stack([b[y : y + seite, x : x + seite] for y, x in zip(ys, xs)]).astype(np.float32)  # noqa: E731
    teil = ziel.with_suffix(".teil.npz")
    np.savez(teil, laut=schnitt(v), sauber=schnitt(g), wb=wb, iso=iso)
    os.replace(teil, ziel)
    return "ok"


def szenen(ordner, ohne, pause=20 * 60):
    """Eigene Bilder -> (Datei, Name). Eine Szene: derselbe Ordner, keine längere Pause dazwischen."""
    je = {}
    for p in sorted(ordner.rglob("*")):
        if p.suffix.lower() not in ENDUNGEN or p.name in ohne:
            continue
        try:
            with rawpy.imread(str(p)) as r:
                t = r.other.timestamp
            je.setdefault(p.parent, []).append((t.timestamp() if hasattr(t, "timestamp") else float(t or 0), p))
        except Exception as e:  # unlesbares Format
            print(f"  {p.name}: ausgelassen: {type(e).__name__}", flush=True)
    for d, bilder in je.items():
        nr, zuletzt = 0, None
        for t, p in sorted(bilder):
            nr += zuletzt is None or t - zuletzt > pause
            zuletzt = t
            yield p, f"eigen-{d.name.replace('__', '_')}-{nr}__{p.stem}"


def arbeit(a):
    art, pfad, name = a
    try:
        return name, (sauber if art == "s" else echt)(pfad, name)
    except Exception as e:  # ein kaputtes Bild soll den Rest nicht aufhalten
        return name, f"ausgelassen: {type(e).__name__}: {e}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--eigene", type=Path, action="append", default=[], help="Ordner mit eigenen scharfen RAWs bis ISO 400")
    a.add_argument("--ohne", type=Path, help="Textdatei: Namen eigener Bilder, die nicht verwendet werden, je Zeile einer")
    a.add_argument("--prozesse", type=int, default=min(6, os.cpu_count() or 1))
    a = a.parse_args()
    for d in (KLEIN, ECHT):
        d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in sorted(ROH.rglob("*.ARW")):
        gt = p.parent.name == "gt"
        szene = p.parent.parent.name if gt else p.parent.name
        jobs.append(("s" if gt else "e", p, f"{szene}__{p.stem}"))
    ohne = set(a.ohne.read_text().splitlines()) if a.ohne else set()
    for ordner in a.eigene:
        eigene = [("s", p, name) for p, name in szenen(ordner, ohne)]
        print(f"{ordner}: {len(eigene)} Bilder, {len({n.split('__')[0] for _, _, n in eigene})} Szenen", flush=True)
        jobs += eigene
    print(len(jobs), "Bilder", flush=True)
    gut = 0
    with cf.ProcessPoolExecutor(a.prozesse, multiprocessing.get_context("spawn")) as pool:
        for i, (name, wie) in enumerate(pool.map(arbeit, jobs), 1):
            gut += wie in ("ok", "schon da")
            if wie not in ("ok", "schon da"):
                print(f"  {name}: {wie}", flush=True)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i} von {len(jobs)}, davon brauchbar {gut}", flush=True)


if __name__ == "__main__":
    main()
