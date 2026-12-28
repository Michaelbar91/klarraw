"""Schritt 2b: ISO-Reihen vom Stativ und Dunkelbilder für das Training vorbereiten.

2b_reihen.py --klarraw ORDNER --reihen reihen
Aufbau: reihen/KAMERA/MOTIV/*.ARW und reihen/KAMERA/dunkel/*.ARW. Dasselbe Motiv heißt bei jeder Kamera gleich.
Ergänzt auch die Rauschwerte der schon vorhandenen echten Ausschnitte, geschätzt wie in KlarRaw."""
import argparse
import concurrent.futures as cf
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np

from gemeinsam import DATEN, ECHT, KLEIN, ROH

vor = __import__("2_vorbereiten")
MENGE, SEITE = 40, 512


def sichere(ziel, **d):
    teil = ziel.with_suffix(".teil.npz")
    np.savez(teil, **d)
    os.replace(teil, ziel)


def rauschwerte(v, klarraw):
    if klarraw not in sys.path:
        sys.path.insert(0, klarraw)
    if not hasattr(os, "process_cpu_count"):  # KlarRaw ist für Python 3.13 geschrieben
        os.process_cpu_count = os.cpu_count
    from klarraw import native, noise

    return np.stack(noise.estimate(np.ascontiguousarray(v, np.float32), native.Taps([[0, 1], [1, 2]], True))).astype(np.float32)


def ergaenze(ziel, klarraw):
    """Vorhandene echte Ausschnitte: Rauschwerte aus dem ganzen Bild dazu."""
    with np.load(ziel) as d:
        if "ab" in d:
            return "schon da"
        d = dict(d)
    szene, stamm = ziel.stem.split("__", 1)
    roh = [p for p in ROH.rglob(f"{stamm}.ARW") if p.parent.name == szene]
    if len(roh) != 1:
        return f"{len(roh)} RAWs dazu gefunden"
    sichere(ziel, **d, ab=rauschwerte(vor.lies(roh[0])[0], klarraw))
    return "ok"


def orte(g, rng):
    """Ausschnitte, bevorzugt dort, wo feine Zeichnung ist; ausgebranntes und ganz dunkles nicht."""
    y = rng.integers(0, (g.shape[0] - SEITE) // 2, MENGE * 4) * 2
    x = rng.integers(0, (g.shape[1] - SEITE) // 2, MENGE * 4) * 2
    wert = []
    for a, b in zip(y, x):
        t = g[a : a + SEITE : 2, b + 1 : b + SEITE : 2]
        s = np.sqrt(np.clip(t, 0, 1) + 1e-4)
        wert.append(np.abs(np.diff(s)).mean() * ((t < 0.9).mean() > 0.9) * (t.mean() > 0.002))
    # drei Viertel nach Zeichnung, der Rest beliebig: glatte Flächen gehören auch dazu
    nach = np.argsort(wert)[::-1]
    n = MENGE * 3 // 4
    wahl = np.concatenate([nach[:n], rng.permutation(nach[n:])[: MENGE - n]])
    return [(y[i], x[i]) for i in wahl]


def reihe(ordner, klarraw):
    bilder = sorted(p for p in ordner.iterdir() if p.suffix.lower() in vor.ENDUNGEN)
    d = []
    for p in bilder:
        with vor.rawpy.imread(str(p)) as r:
            d.append((float(r.other.iso_speed or 0), p))
    d.sort()
    if len(d) < 2:
        return f"nur {len(d)} Bilder"
    szene, kamera = f"reihe-{ordner.name}", ordner.parent.name.replace(" ", "")
    (iso0, p0), rest = d[0], d[1:]
    if iso0 > 500:
        return f"kleinste ISO {iso0:.0f}, als Vorlage zu hoch"
    g = vor.lies(p0)[0]
    stellen = orte(g, np.random.default_rng(len(ordner.name) + len(kamera)))
    schnitt = lambda b: np.stack([b[y : y + SEITE, x : x + SEITE] for y, x in stellen]).astype(np.float32)  # noqa: E731
    n = 0
    for iso, p in rest:
        ziel = ECHT / f"{szene}__{kamera}-{p.stem}.npz"
        if iso <= iso0 or ziel.exists():
            n += ziel.exists()
            continue
        v, wb, _ = vor.lies(p)
        if v.shape != g.shape:
            continue
        sichere(ziel, laut=schnitt(v), sauber=schnitt(g), wb=wb, iso=iso, ab=rauschwerte(v, klarraw), ort=np.float32(stellen))
        n += 1
    wie = vor.sauber(p0, f"{szene}__{kamera}-{p0.stem}") if iso0 <= 400 else "Vorlage nur für Paare"
    return f"{n} Paare gegen ISO {iso0:.0f}, Vorlage {wie}"


def dunkel(pfad, kamera):
    ziel = DATEN / "dunkel" / f"{kamera}-{pfad.stem}.npz"
    if ziel.exists():
        return "schon da"
    v, _, iso = vor.lies(pfad)
    b = np.stack([v[::2, ::2], v[::2, 1::2], v[1::2, ::2], v[1::2, 1::2]])
    b = b - np.median(b[:, ::7, ::7], (1, 2), keepdims=True)
    s = float(b.clip(-0.05, 0.05).std())
    b[np.abs(b) > max(8 * s, 1e-3)] = 0  # heiße Pixel: die nimmt KlarRaw schon vor dem Netz heraus
    h, w = b.shape[1:]
    b = b[:, (h - 1536) // 2 : (h + 1536) // 2, (w - 2048) // 2 : (w + 2048) // 2]
    je = max(float(np.abs(b).max()), 1e-6) / 32000
    sichere(ziel, iso=iso, je=je, b=np.round(b / je).astype(np.int16))
    return f"ISO {iso:.0f}, Rauschen {s * 1e4:.2f}"


def arbeit(a):
    f, name, *rest = a
    try:
        return name, {"e": ergaenze, "r": reihe, "d": dunkel}[f](*rest)
    except Exception as e:  # ein kaputtes Bild soll den Rest nicht aufhalten
        return name, f"ausgelassen: {type(e).__name__}: {e}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--klarraw", type=Path, required=True, help="Ordner, in dem das Paket klarraw liegt")
    a.add_argument("--reihen", type=Path, help="Ordner KAMERA/MOTIV")
    a.add_argument("--prozesse", type=int, default=min(6, os.cpu_count() or 1))
    a = a.parse_args()
    k = str(a.klarraw.resolve())
    for d in (KLEIN, ECHT, DATEN / "dunkel"):
        d.mkdir(parents=True, exist_ok=True)
    jobs = [("e", p.stem, p, k) for p in sorted(ECHT.glob("*.npz")) if not p.name.startswith("reihe-") and ".teil" not in p.name]
    for o in sorted(a.reihen.glob("*/*")) if a.reihen else []:
        if o.is_dir() and o.name.lower() == "dunkel":
            jobs += [("d", f"dunkel {o.parent.name} {p.name}", p, o.parent.name.replace(" ", "")) for p in sorted(o.iterdir()) if p.suffix.lower() in vor.ENDUNGEN]
        elif o.is_dir():
            jobs.append(("r", f"{o.parent.name} / {o.name}", o, k))
    still = 0
    with cf.ProcessPoolExecutor(a.prozesse, multiprocessing.get_context("spawn")) as pool:
        for job, (name, wie) in zip(jobs, pool.map(arbeit, jobs)):
            if job[0] == "e" and wie in ("ok", "schon da"):
                still += 1
            else:
                print(f"  {name}: {wie}", flush=True)
    print(f"{still} vorhandene echte Aufnahmen mit Rauschwerten")


if __name__ == "__main__":
    main()
