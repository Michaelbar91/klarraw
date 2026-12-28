"""Netze an einer ISO-Reihe vom Stativ vergleichen, so wie KlarRaw sie einsetzt.

6_vergleichen.py KLARRAW REIHE AUSGABE name=datei.onnx ... ; der Name entscheidet über die Bauart:
beginnt er mit "greycard", rechnet KlarRaw ihn als Greycard, sonst als Okeinla.
Wahrheit ist die Aufnahme mit der kleinsten ISO: ihre Messwerte, nicht ein daraus gerechnetes Bild.
Ihr eigenes Rauschen trifft alle Netze gleich."""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

if not hasattr(os, "process_cpu_count"):  # KlarRaw ist für Python 3.13 geschrieben
    os.process_cpu_count = os.cpu_count
sys.path[:0] = [sys.argv[1]]
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from klarraw import engines, models, native, pipeline, render  # noqa: E402

warnings.filterwarnings("ignore", "All-NaN slice")
S, RAND = 512, 48
JE_ART = dict(zip(("Licht", "Zeichnung", "bunt", "glatt"), map(int, os.environ.get("ORTE", "4,4,2,3").split(","))))
GRUEN = np.array([0.25, 0.5, 0.25], np.float32)


def weich(a, s):
    return native.smooth(np.ascontiguousarray(a, np.float32), s)


def sicht(a):
    return np.sign(a) * (np.sqrt(np.abs(a) + 1e-3) - np.sqrt(1e-3))


def lanczos(a, d, achse):
    """Um den Bruchteil d verschieben: aus(i) = a(i + d)."""
    ganz = int(np.floor(d + 0.02))
    a, d = np.roll(a, -ganz, achse) if ganz else a, d - ganz
    if abs(d) < 0.02:
        return a
    k = np.arange(-3, 5) - d
    w = np.sinc(k) * np.sinc(k / 4) * (np.abs(k) < 4)
    return sum(np.roll(a, -i, achse) * np.float32(g) for i, g in zip(range(-3, 5), w / w.sum()))


def grob(a, b):
    """Ganzzahliger Versatz: a(y + dy, x + dx) liegt auf b(y, x)."""
    f = np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean()))
    c = np.fft.irfft2(f / (np.abs(f) + 1e-9), a.shape)
    y, x = np.unravel_index(c.argmax(), c.shape)
    return [int((v + n // 2) % n - n // 2) for v, n in zip((y, x), a.shape)]


def fein(a, b, d=(0.0, 0.0)):
    """Bruchteil dazu, kleinste Quadrate auf geglätteter Helligkeit. -> (dy, dx), Restfehler."""
    r = np.s_[16:-16, 16:-16]
    d = np.array(d, float)
    for _ in range(8):
        v = lanczos(lanczos(a, d[0], 0), d[1], 1)
        gy, gx = np.gradient(v)
        m = np.stack([gy[r].ravel(), gx[r].ravel(), v[r].ravel(), np.ones(v[r].size)], 1)
        z = np.linalg.lstsq(m, b[r].ravel(), rcond=None)[0]
        d = np.clip(d + z[:2] / max(z[2], 0.2), -3, 3)
    v = lanczos(lanczos(a, d[0], 0), d[1], 1)[r]
    k = np.polyfit(v.ravel(), b[r].ravel(), 1)
    return d, float(np.std(np.polyval(k, v) - b[r]) / (b[r].mean() + 1e-6))


def hell(f, y, x, n=S, sigma=2.0):
    """Geglättete Helligkeit aus dem Mosaik."""
    p = f.x[y : y + n, x : x + n] * f.wb[f.cfa][np.ix_((y + np.arange(n)) % 2, (x + np.arange(n)) % 2)]
    p = np.minimum(p, 1.0)
    return sicht(weich(p, sigma))


def farbe_an(f, y, x, n=S):
    return f.cfa[np.ix_((y + np.arange(n)) % 2, (x + np.arange(n)) % 2)]


def zellen(a, farbe, gut):
    """Mittel je Farbe in 4x4 Pixeln -> (h/4, w/4, 3), NaN wo etwas ausgebrannt ist."""
    h, w = a.shape
    aus = []
    for c in range(3):
        m = (farbe == c).astype(np.float32)
        z = lambda v: v.reshape(h // 4, 4, w // 4, 4).sum((1, 3))  # noqa: E731
        aus.append(z(a * m) / z(m))
    aus = np.stack(aus, -1)
    aus[z((~gut).astype(np.float32)) > 0] = np.nan
    return aus


def hoch(a, farbe):
    """Feine Zeichnung: Grün gegen das Grün rundum."""
    m = (farbe == 1).astype(np.float32)
    return (a - weich(a * m, 1.5) / np.maximum(weich(m, 1.5), 1e-3)) * m


def orte(f, zweite, versatz):
    """Ausschnitte aussuchen, nur nach der Vorlage; was sich bewegt hat, bleibt draußen."""
    y0, x0, h, w = f.crop
    liste = []
    for y in range(y0 + 256, y0 + h - S - 128, S // 2):
        for x in range(x0 + 256, x0 + w - S - 256, S // 2):
            y, x = y // 2 * 2, x // 2 * 2
            a = f.x[y : y + S, x : x + S]
            wb = a * f.wb[farbe_an(f, y, x)]
            voll = a > 0.95
            l = weich(np.minimum(wb, 1), 2.0)
            nah = weich(voll.astype(np.float32), 5.0)
            ring = ((nah > 0.002) & ~voll & (l < 0.25)).mean() if 12 < voll.sum() < 0.04 * a.size else 0
            g = hoch(a, farbe_an(f, y, x))
            m = np.median(l)
            rausch = float(f.a[1] * max(m, 0) + f.b[1])
            zeichnung = max(float(np.mean(g[g != 0] ** 2)) - rausch, 0) ** 0.5 / (m + 0.01)
            z = zellen(np.minimum(wb, 1), farbe_an(f, y, x), ~voll)
            bunt = float(np.nanmean(np.nanmax(z, -1) - np.nanmin(z, -1))) / (m + 0.02) if not voll.all() else 0
            liste.append((y, x, dict(Licht=ring, Zeichnung=zeichnung * (voll.mean() < 0.001), bunt=bunt * (m > 0.02) * (voll.mean() < 0.01), glatt=(m > 0.015) * (voll.sum() == 0) / (zeichnung + 0.01)), m))
    aus = []
    for art, zahl in JE_ART.items():
        for y, x, wert, m in sorted(liste, key=lambda t: -t[2][art]):
            if zahl == 0 or wert[art] <= 0:
                break
            if any(abs(y - b) < S and abs(x - c) < S for _, b, c in aus):
                continue
            d, rest = fein(hell(zweite, y + versatz[0], x + versatz[1]), hell(f, y, x))
            if rest > 0.12 or np.abs(d).max() > 2.9:
                print(f"  ausgelassen (bewegt oder unscharf ausgerichtet): {art} {y},{x} Rest {rest:.2f}")
                continue
            aus.append((art, y, x))
            zahl -= 1
    return aus


def rechne(f, name, datei, y, x, seite):
    art = "greycard-best" if name.startswith("greycard") else "okeinla"
    models.weights = lambda *a, **k: Path(datei)
    st = pipeline.Settings.of({"model": art, "auto_strength": False, "sharpen": "off"})
    return pipeline.denoise(f, st, (y, x, seite, seite))[0]


def main():
    _, _, reihe, ziel, *netze = sys.argv
    netze = dict(n.split("=", 1) for n in netze)
    ziel = Path(ziel)
    ziel.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = pipeline.Settings.of({})
    f = sorted((pipeline.load(p, st) for p in sorted(Path(reihe).iterdir()) if p.suffix.lower() == ".arw"), key=lambda f: f.iso)
    v, rest = f[0], f[1:]
    print(f"Vorlage ISO {v.iso:.0f}, geprüft: {[int(g.iso) for g in rest]}, {time.time() - t0:.0f} s", flush=True)
    H, W = (n // 2 * 2 for n in v.shape)
    klein = lambda g: sicht(g.x[:H, :W].reshape(H // 2, 2, W // 2, 2).mean((1, 3)))  # noqa: E731
    k0 = klein(v)
    versatz = {}
    for g in rest:
        d = grob(klein(g), k0)
        versatz[id(g)] = [2 * d[0], 2 * d[1]]
        print(f"  ISO {g.iso:.0f}: Versatz {versatz[id(g)]} Pixel, blur {g.blur}")
    wo = orte(v, rest[0], versatz[id(rest[0])])
    print("Ausschnitte:", wo, flush=True)
    werte, bilder = [], {}
    B = S + 2 * RAND
    fertig = {}
    for name, datei in netze.items():  # je Netz am Stück, sonst lädt KlarRaw es jedes Mal neu
        engines.release()
        for g in rest:
            dy, dx = versatz[id(g)]
            for i, (_, y, x) in enumerate(wo):
                fertig[name, id(g), i] = rechne(g, name, datei, y + dy - RAND, x + dx - RAND, B)
        print(f"  {name} gerechnet, {time.time() - t0:.0f} s", flush=True)
    innen = np.s_[RAND:-RAND, RAND:-RAND]
    for i, (art, y, x) in enumerate(wo):
        farbe = farbe_an(v, y, x)
        r = v.x[y : y + S, x : x + S]
        vor = v.demosaic(True)[y : y + S, x : x + S]
        for g in rest:
            dy, dx = versatz[id(g)]
            d, unruhe = fein(hell(g, y + dy, x + dx), hell(v, y, x))
            roh = g.demosaic(True)[y + dy - RAND : y + dy + S + RAND, x + dx - RAND : x + dx + S + RAND]
            ruck = lambda a: lanczos(lanczos(a, d[0], 0), d[1], 1)[innen]  # noqa: E731
            alle = {"unbearbeitet": roh, **{n: fertig[n, id(g), i] for n in netze}}
            alle = {n: ruck(a) for n, a in alle.items()}
            m0 = alle["unbearbeitet"]
            gut = (r < 0.9) & (m0.max(-1) < 0.9)
            an = lambda a: np.take_along_axis(a, farbe[..., None], 2)[..., 0]  # noqa: E731
            # Belichtung und Lichtfarbe der Aufnahmen angleichen: ein Faktor je Farbe, für alle Netze derselbe
            k = np.array([r[gut & (farbe == c)].sum() / an(m0)[gut & (farbe == c)].sum() for c in range(3)], np.float32)
            wbk = v.wb.astype(np.float32)[farbe]
            rw = r * wbk
            pegel = np.maximum(weich(np.minimum(rw, 1), 3.0), 0)
            skala = 0.5 / np.sqrt(pegel + 0.002)
            var = (v.a[farbe] * np.maximum(r, 0) + v.b[farbe]) * wbk**2
            hr = hoch(rw * skala, farbe)
            nah = weich((~gut).astype(np.float32), 4.0) > 0.004
            nah = nah.reshape(S // 4, 4, S // 4, 4).mean((1, 3)) > 0.5
            zr = zellen(rw * skala, farbe, gut)
            for n, a in alle.items():
                aw = an(a * k) * wbk
                q = ((aw - rw) * skala)[gut]
                za = zellen(aw * skala, farbe, gut)
                e = za - zr
                chroma = np.stack([e[..., 0] - e[..., 1], e[..., 2] - e[..., 1]], -1)
                ha = hoch(aw * skala, farbe)
                gg = gut & (farbe == 1)
                bekannt = ~np.isnan(chroma[..., 0])
                werte.append(dict(netz=n, iso=int(g.iso), art=art, ort=i,
                                  fehler=100 * float(np.sqrt(max((q**2).mean() - (var * skala**2)[gut].mean(), 0))),
                                  farbe=100 * float(np.sqrt((chroma[bekannt] ** 2).mean())),
                                  rand=100 * float(np.sqrt((chroma[bekannt & nah] ** 2).mean())) if (bekannt & nah).sum() > 20 else None,
                                  zeichnung=float((ha[gg] * hr[gg]).mean()) if art == "Zeichnung" else None,
                                  versatz=[round(float(t), 2) for t in d], unruhe=round(unruhe, 3)))  # fmt: skip
            bilder[int(g.iso), i] = {**{n: a * k for n, a in alle.items()}, f"Vorlage ISO {v.iso:.0f}": vor}
    # 100 % = was die rauschärmste geprüfte Aufnahme unbearbeitet mit der Vorlage gemeinsam hat:
    # beide rauschen unabhängig, gemeinsam ist ihnen nur das Motiv
    for e in werte:
        if e["art"] == "Zeichnung":
            e["bezug"] = next(b["zeichnung"] for b in werte if b["ort"] == e["ort"] and b["netz"] == "unbearbeitet" and b["iso"] == int(rest[0].iso))
    for e in werte:
        if e["art"] == "Zeichnung":
            e["zeichnung"] = 100 * e["zeichnung"] / e.pop("bezug")
    (ziel / "werte.json").write_text(json.dumps(werte))
    tabelle(werte, ["unbearbeitet", *netze], [int(g.iso) for g in rest])
    for g in rest:
        zeige(v, bilder, int(g.iso), wo, ziel / f"iso{int(g.iso):05d}.png")
    print(f"fertig nach {time.time() - t0:.0f} s, Bilder in {ziel}")


def tabelle(werte, namen, isos):
    def m(**w):
        feld = w.pop("feld")
        z = [e[feld] for e in werte if e[feld] is not None and all(e[k] == s for k, s in w.items())]
        return f"{np.mean(z):8.2f}" if z else "       -"

    for feld, art, titel in (("fehler", None, "Fehler gesamt"), ("farbe", None, "Farbfehler gesamt"), ("farbe", "glatt", "Farbfehler in glatten Flächen"), ("fehler", "glatt", "Fehler in glatten Flächen"),
                             ("fehler", "Zeichnung", "Fehler in feiner Zeichnung"), ("zeichnung", "Zeichnung", "wiedergefundene Zeichnung, 100 = alles"), ("rand", None, "Farbfehler am Lichtrand")):  # fmt: skip
        print(f"\n{titel}\n{'ISO':>16}" + "".join(f"{i:8d}" for i in isos))
        for n in namen:
            print(f"{n:>16}" + "".join(m(feld=feld, netz=n, iso=i, **({"art": art} if art else {})) for i in isos))


def zeige(f, bilder, iso, wo, datei, seite=170, gross=420):
    schrift = ImageFont.load_default(20)
    zeilen = [i for i, (a, *_) in enumerate(wo) if sum(b[0] == a for b in wo[:i]) < 2]
    spalten = list(bilder[iso, zeilen[0]])
    bild = Image.new("RGB", (len(spalten) * (gross + 6), len(zeilen) * (gross + 6) + 34), "white")
    z = ImageDraw.Draw(bild)
    for s, n in enumerate(spalten):
        z.text((s * (gross + 6) + 8, 5), n + (f" ISO {iso}" if n == "unbearbeitet" else ""), "black", schrift)
    for k, i in enumerate(zeilen):
        art, y, x = wo[i]
        b = bilder[iso, i]
        v = b[spalten[-1]] @ GRUEN
        if art == "Licht":  # dunkle Umgebung eines Lichtpunkts
            wert = weich(((v > 0.85)).astype(np.float32), 8.0) * (weich(v, 12.0) < 0.3)
        elif art == "Zeichnung":
            wert = weich(np.abs(v - weich(v, 2.0)), 25.0)
        else:
            wert = -np.hypot(*np.mgrid[-S // 2 : S // 2, -S // 2 : S // 2])
        q = seite // 2
        py, px = np.unravel_index(wert[q:-q, q:-q].argmax(), (S - 2 * q, S - 2 * q))
        aus = np.s_[py : py + seite, px : px + seite]
        w = 0.75 / max(float(np.quantile((b[spalten[-1]][aus] * f.wb / f.wb[1]) @ GRUEN, 0.97)), 0.01)
        for s, n in enumerate(spalten):
            t = render.srgb8(f, np.ascontiguousarray(b[n][aus], np.float32), min(w, 12))
            bild.paste(Image.fromarray(np.asarray(t)).resize((gross, gross), Image.NEAREST), (s * (gross + 6), 34 + k * (gross + 6)))
    bild.save(datei)


if __name__ == "__main__":
    main()
