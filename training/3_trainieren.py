"""Schritt 3: Okeinla oder Greycard nachtrainieren. Setzt nach einem Abbruch beim letzten Zwischenstand fort."""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from gemeinsam import DATEN, ECHT, GEWICHTE, KLEIN, LAEUFE, WEISS, netz, rechne, zurueckgehalten
from stoerung import RAND, Dunkel, aufnahme
from verlust import echt_fehler, farbe, flecken, lichtrand, sicht, verlust, verlust_echt

SEITE = 256


def sichere(inhalt, ziel):
    """Erst ganz auf die Platte, dann umbenennen: ein Absturz hinterlässt nie einen halben Stand."""
    teil = ziel.with_suffix(".teil")
    with open(teil, "wb") as f:
        torch.save(inhalt, f)
        f.flush()
        os.fsync(f.fileno())
    teil.replace(ziel)


class Bilder:
    """Alle Vorlagen im Arbeitsspeicher, zufällige Ausschnitte davon."""

    def __init__(self, geprueft):
        self.b = []
        for p in sorted(KLEIN.glob("*.npy")):
            if p.name.endswith((".wb.npy", ".teil.npy")) or zurueckgehalten(p.stem) != geprueft:
                continue
            self.b.append((p.stem.split("__")[0], np.load(p), np.load(p.with_suffix(".wb.npy"))))
        self.szenen = {}
        for i, (s, _, _) in enumerate(self.b):
            self.szenen.setdefault(s, []).append(i)
        self.namen = sorted(self.szenen)

    def ziehe(self, n, rng, dev):
        L = SEITE + 2 * RAND
        x, wb = np.empty((n, L, L, 3), np.uint16), np.empty((n, 3), np.float32)
        for i in range(n):
            szene = self.szenen[self.namen[rng.integers(len(self.namen))]]
            _, b, w = self.b[szene[rng.integers(len(szene))]]
            best = -1.0
            for _ in range(rng.integers(1, 5)):  # mal irgendwo, mal bevorzugt dort, wo etwas los ist
                y, z = rng.integers(b.shape[0] - L + 1), rng.integers(b.shape[1] - L + 1)
                t = b[y : y + L, z : z + L]
                g = t[::4, ::4, 1].astype(np.float32)
                was = float(np.abs(np.diff(g)).mean() / (g.mean() + 300))
                if was > best:
                    best, x[i] = was, t
            if rng.random() < 0.5:
                x[i] = x[i, ::-1].copy()
            if rng.random() < 0.5:
                x[i] = x[i, :, ::-1].copy()
            if rng.random() < 0.5:
                x[i] = x[i].transpose(1, 0, 2).copy()
            wb[i] = w
        t = torch.from_numpy(x.astype(np.float32)).to(dev).permute(0, 3, 1, 2)
        aus = (t[:, 1:2] >= 65535).float()
        return t / WEISS, aus, torch.from_numpy(wb).to(dev)


def passt(laut, sauber):
    """Einen Ausschnitt beider Aufnahmen vergleichen. -> (Faktor je Farbe, Gleichungen für den Versatz)"""
    ok = (sauber < 0.9).all(0) & (laut < 0.9).all(0)
    if ok.mean() < 0.5:
        return None
    f = np.array([laut[k][ok].mean() / max(sauber[k][ok].mean(), 1e-6) for k in range(4)], np.float32)
    v = [np.where(ok, v.mean(0), 0).astype(np.float32) for v in (laut, sauber * f[:, None, None])]
    v = [F.avg_pool2d(torch.sqrt(torch.from_numpy(t)[None, None].clamp(min=0) + 1e-3), 5, 1)[0, 0].numpy() for t in v]
    dy, dx = (t[2:-2, 2:-2].ravel() for t in np.gradient(v[1]))
    m = np.stack([dy, dx, np.ones_like(dy)], 1).astype(np.float64)
    d = (v[0] - v[1])[2:-2, 2:-2].ravel().astype(np.float64)
    return f, (m.T @ m, m.T @ d, d @ d, len(d))


def versatz(gleichungen):
    """-> (Versatz v in Pixeln: laut(y) = sauber(y + v), wie unsicher er ist). Die Mittelung über 5x5 zählt als 25 Messwerte weniger."""
    n, r, q, z = (sum(t) for t in zip(*gleichungen))
    n = n + 1e-9 * np.eye(3)
    v = np.linalg.solve(n, r)
    streu = np.sqrt(np.linalg.inv(n).diagonal()[:2].max() * max(q - v @ r, 0) / z * 25)
    return 2 * v[:2], float(2 * streu)


def feld(orte, w, u):
    """Versatz als lineares Feld über das Bild: Ein Stativ sinkt und dreht sich ein wenig."""
    m = np.concatenate([np.ones((len(orte), 1)), (orte - orte.mean(0)) / 4000], 1)
    g = 1 / (u**2 + 0.05**2)
    for _ in range(4):
        n = (m * g[:, None]).T @ m + np.diag([1e-6, 10, 10])
        soll = m @ np.linalg.solve(n, (m * g[:, None]).T @ w)
        ab = np.hypot(*(w - soll).T)
        g = 1 / (u**2 + 0.05**2) / (1 + (ab / 0.15) ** 2)
    return soll


def ruhig(laut, sauber, ab):
    """Hat sich im Ausschnitt nichts bewegt und kein Licht geändert? Mittelwerte über 32x32 Pixel."""
    l, s = (F.avg_pool2d(torch.from_numpy(v[1:3].mean(0)[None, None]), 16)[0, 0].numpy() for v in (laut, sauber))
    voll = F.max_pool2d(torch.from_numpy(sauber.max(0)[None, None]), 16)[0, 0].numpy() > 0.85
    streu = np.sqrt(np.maximum(ab[0, 1] * s + ab[1, 1], 0) / 512)
    return not ((np.abs(l - s) > 0.05 * s + 5 * streu + 3e-4) & ~voll).any()


def einheitlich(laut, sauber, w):
    """Ist der Ausschnitt als Ganzes verschoben, oder jedes Viertel anders (Zweige, Tiefe, Drehung)?"""
    h, b = (n // 2 for n in laut.shape[1:])
    for t in (np.s_[:, :h, :b], np.s_[:, :h, b:], np.s_[:, h:, :b], np.s_[:, h:, b:]):
        q = passt(laut[t], sauber[t])
        if q:
            v, u = versatz([q[1]])
            if np.hypot(*(v - w)) - 3 * u > 0.25:
                return False
    return True


class Echte:
    """Echte verrauschte Ausschnitte mit der sauberen Aufnahme derselben Szene. Beide liegen oft um
    Bruchteile von Pixeln auseinander; nicht ausgeglichen, würde das Unschärfe belohnen."""

    def __init__(self, geprueft):
        self.paare, self.reihe, bilder, raus = [], [], 0, 0
        for p in sorted(ECHT.glob("*.npz")):
            if zurueckgehalten(p.stem) != geprueft or p.name.endswith(".teil.npz"):
                continue
            bilder += 1
            with np.load(p) as d:
                laut, sauber, wb, iso = self.packe(d["laut"]), self.packe(d["sauber"]), d["wb"].astype(np.float32), float(d["iso"])
                ab = d["ab"].astype(np.float32) if "ab" in d else None
                ort = d["ort"] if "ort" in d else None
            if ab is None:
                raise SystemExit(f"{p.name}: Rauschwerte fehlen, erst 2b_reihen.py laufen lassen")
            ganz = np.zeros(2, int)  # in Schritten von 2 Pixeln, sonst passen die Farben nicht aufeinander
            for _ in range(3):
                l, s = self.ueberlappt(laut, sauber, ganz)
                e = [passt(x, t) for x, t in zip(l, s)]
                if not any(e):
                    break
                weit, streu = versatz([t[1] for t in e if t])
                if np.abs(weit).max() <= 1.1 or np.abs(ganz).max() > 12:
                    break
                ganz = ganz + np.round(weit / 2).astype(int)
            if not any(e) or np.abs(weit).max() > 1.1 or streu > 0.07:
                raus += 1
                continue
            e = [q if q and ((0.5 < q[0]) & (q[0] < 2)).all() else None for q in e]
            wu = [versatz([q[1]]) if q else (weit, 9.0) for q in e]
            soll = [weit] * len(e) if ort is None else feld(ort, np.array([t[0] for t in wu]), np.array([t[1] for t in wu]))
            for i, (x, t, q, (w, u), er) in enumerate(zip(l, s, e, wu, soll)):
                d = w if u < 0.03 else er
                if q is None or np.abs(d).max() > 1.8:
                    continue
                if ort is None:
                    if np.hypot(*(w - er)) - 3 * u > 0.2:  # dort hat sich etwas bewegt
                        continue
                elif geprueft and i % 4 or not ruhig(x, t * q[0][:, None, None], ab) or not einheitlich(x, t, d):
                    continue
                (self.reihe if p.name.startswith("reihe-") else self.paare).append((x.copy(), t * q[0][:, None, None], wb, -d.astype(np.float32), iso, ab))
        print(f"echte Aufnahmen{' zum Prüfen' if geprueft else ''}: {bilder - raus} von {bilder} brauchbar, {len(self.paare)} Ausschnitte, vom Stativ {len(self.reihe)}", flush=True)

    @staticmethod
    def ueberlappt(laut, sauber, ganz):
        """laut(y) und sauber(y + ganz), wo es beide gibt."""
        (h, w), (a, b) = laut.shape[2:], ganz
        return (laut[..., max(0, -a) : h - max(0, a), max(0, -b) : w - max(0, b)],
                sauber[..., max(0, a) : h - max(0, -a), max(0, b) : w - max(0, -b)])  # fmt: skip

    @staticmethod
    def packe(v):
        return np.stack([v[:, ::2, ::2], v[:, ::2, 1::2], v[:, 1::2, ::2], v[:, 1::2, 1::2]], 1)

    def ziehe(self, n, rng, dev):
        x, t, wb, d, ab = [], [], [], [], []
        L = SEITE // 2
        for _ in range(n):
            q = self.reihe if self.reihe and (rng.random() < 0.6 or not self.paare) else self.paare
            laut, sauber, w, v, _, r = q[rng.integers(len(q))]
            y, z = rng.integers(0, laut.shape[1] - L + 1), rng.integers(0, laut.shape[2] - L + 1)
            x.append(laut[:, y : y + L, z : z + L])
            t.append(sauber[:, y : y + L, z : z + L])
            wb.append(w)
            d.append(v)
            ab.append(r)
        x, t, wb, d, ab = (torch.from_numpy(np.stack(v)).to(dev) for v in (x, t, wb, d, ab))
        return x.clamp(max=1), t, wb, d, ab


@torch.no_grad()
def pruefe(m, alt, bilder, echte, dev, kopf):
    """Beide Netze an denselben, nie trainierten Bildern. Kleiner ist besser."""
    m.eval()
    zeilen, werte = [], {}

    for iso in (100, 800, 6400, 25600):
        s = np.zeros((2, 4))
        for k in range(4):
            g = torch.Generator(dev).manual_seed(1000 * iso + k)
            szene, aus, wb = bilder.ziehe(8, np.random.default_rng(iso + k), dev)
            x, ziel, gilt, wb, ab = aufnahme(szene, aus, wb, g, iso, punkte=1.0)
            rand = lichtrand(ziel) * gilt
            for i, n in enumerate((alt, m)):
                d = sicht(rechne(n, x, ab), wb) - sicht(ziel, wb)
                bunt = farbe(d).abs().mean(1, keepdim=True)
                s[i] += [
                    float((d.abs() * gilt).mean()), float((bunt * gilt).mean()),
                    float((bunt * rand).sum() / rand.sum().clamp(min=1)), float(flecken(d * gilt)),
                ]  # fmt: skip
        werte[f"iso{iso}"] = s = s / 4 * 100
        zeilen.append(f"  künstlich ISO {iso:>5}   Fehler {s[0, 0]:.3f} -> {s[1, 0]:.3f}   Farbe {s[0, 1]:.3f} -> {s[1, 1]:.3f}   Lichtrand {s[0, 2]:.3f} -> {s[1, 2]:.3f}   Flecken {s[0, 3]:.3f} -> {s[1, 3]:.3f}")
    for name, paare, von, bis in (("echt bis 6400", echte.paare, 0, 6400), ("echt darüber", echte.paare, 6401, 1e9),
                                  ("Stativ bis 6400", echte.reihe, 0, 6400), ("Stativ darüber", echte.reihe, 6401, 1e9)):  # fmt: skip
        s, k = np.zeros((2, 2)), 0
        for x, t, w, d, iso, ab in paare:
            if not von <= iso <= bis:
                continue
            h, b = (v // 16 * 16 for v in x.shape[1:])
            x, t, w, d, ab = (torch.from_numpy(v)[None].to(dev) for v in (x[:, :h, :b], t[:, :h, :b], w, d, ab))
            for i, n in enumerate((alt, m)):
                s[i] += [float(v) for v in echt_fehler(rechne(n, x.clamp(max=1), ab), t, w, d)]
            k += 1
        if k:
            werte[name] = s = s / k * 100
            zeilen.append(f"  {name:<20} Fehler {s[0, 0]:.3f} -> {s[1, 0]:.3f}   Feines {s[0, 1]:.3f} -> {s[1, 1]:.3f}   ({k} Ausschnitte)")
    print(kopf + " (Original -> neu, kleiner ist besser)", *zeilen, sep="\n", flush=True)
    return {k: np.asarray(v).round(4).tolist() for k, v in werte.items()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="probe")
    a.add_argument("--netz", choices=("okeinla", "greycard"), default="okeinla")
    a.add_argument("--schritte", type=int, default=20000)
    a.add_argument("--stapel", type=int, default=16, help="Ausschnitte je Schritt; kleiner, wenn der Grafikspeicher nicht reicht")
    a.add_argument("--rate", type=float, default=1e-4)
    a.add_argument("--echt", type=float, default=0.25, help="Anteil echter verrauschter Bilder mit sauberer Aufnahme derselben Szene")
    a.add_argument("--von", type=Path, help="mit diesem Stand beginnen statt mit dem Original")
    a.add_argument("--pruefen", type=int, default=1000, help="alle so viele Schritte prüfen und speichern")
    a.add_argument("--nur-pruefen", action="store_true")
    a = a.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        # bewusst volle Genauigkeit: bfloat16 rundet auf 0,4 %, das ist für RAW-Werte zu grob
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        print(torch.cuda.get_device_name(0), flush=True)
    else:
        print("Achtung: keine Grafikkarte gefunden, auf dem Prozessor dauert es viel zu lange", flush=True)
    lauf = LAEUFE / a.name
    lauf.mkdir(parents=True, exist_ok=True)
    alt = netz(GEWICHTE / f"{a.netz}.pt").to(dev).eval().requires_grad_(False)
    m = netz(a.von or GEWICHTE / f"{a.netz}.pt").to(dev)
    if m.art != a.netz:
        raise SystemExit(f"{a.von} ist {m.art}, nicht {a.netz}")
    ema = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), a.rate, betas=(0.9, 0.99), weight_decay=0)
    schritt = 0
    if (lauf / "stand.pt").exists():
        d = torch.load(lauf / "stand.pt", map_location=dev, weights_only=True)
        m.load_state_dict(d["netz"]), ema.load_state_dict(d["ema"]), opt.load_state_dict(d["opt"])
        schritt = d["schritt"]
        print("weiter ab Schritt", schritt, flush=True)
    lern, test = Bilder(False), Bilder(True)
    lern_e, test_e = Echte(False), Echte(True)
    dunkel = Dunkel(DATEN / "dunkel", dev)
    print(f"{len(dunkel.b)} Dunkelbilder", flush=True)
    print(f"{len(lern.b)} Vorlagen aus {len(lern.namen)} Szenen, {len(test.namen)} Szenen zurückgehalten, "
          f"{len(lern_e.paare) + len(lern_e.reihe)} + {len(test_e.paare) + len(test_e.reihe)} echte Ausschnitte", flush=True)  # fmt: skip
    if not lern.b or not test.b:
        raise SystemExit("Zu wenige Bilder: erst 1_laden.py und 2_vorbereiten.py laufen lassen")
    if a.nur_pruefen or schritt == 0:
        pruefe(ema, alt, test, test_e, dev, f"Schritt {schritt}")
        if a.nur_pruefen:
            return
    n_echt = round(a.stapel * a.echt) if lern_e.paare or lern_e.reihe else 0
    n = a.stapel - n_echt
    t0, summe, seit, erster = time.time(), 0.0, 0, schritt
    while schritt < a.schritte:
        rng = np.random.default_rng([7, schritt])
        g = torch.Generator(dev).manual_seed(schritt)
        rate = a.rate * min(1, (schritt + 1) / 500) * (0.05 + 0.95 * (1 + math.cos(math.pi * schritt / a.schritte)) / 2)
        for p in opt.param_groups:
            p["lr"] = rate
        szene, aus, wb = lern.ziehe(n, rng, dev)
        d = dunkel.ziehe(n, SEITE // 2, SEITE // 2, rng) if dunkel.b else None
        x, ziel, gilt, wb, ab = aufnahme(szene, aus, wb, g, dunkel=d)
        if n_echt:
            xe, te, wbe, de, abe = lern_e.ziehe(n_echt, rng, dev)
            x, ab = torch.cat([x, xe]), torch.cat([ab, abe])
        y = rechne(m, x, ab)
        v = verlust(y[:n], ziel, gilt, wb)
        if n_echt:
            v = v + a.echt * verlust_echt(y[n:], te, wbe, de)
        opt.zero_grad(set_to_none=True)
        v.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        schritt += 1
        with torch.no_grad():
            k = min(0.999, (1 + schritt) / (10 + schritt))
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - k)
        summe, seit = summe + float(v.detach()), seit + 1
        if schritt % 50 == 0 or schritt == a.schritte:
            je = (time.time() - t0) / (schritt - erster)
            voll = f", Grafikspeicher {torch.cuda.max_memory_allocated() / 1e9:.1f} GB" if dev.type == "cuda" else ""
            print(f"{schritt:>6}/{a.schritte}  Verlust {summe / seit:.4f}  {je:.2f} s je Schritt, noch {je * (a.schritte - schritt) / 3600:.1f} h{voll}", flush=True)
            summe, seit = 0.0, 0
        if schritt % a.pruefen == 0 or schritt == a.schritte:
            w = pruefe(ema, alt, test, test_e, dev, f"Schritt {schritt}")
            with open(lauf / "verlauf.jsonl", "a") as f:
                f.write(json.dumps({"schritt": schritt, **w}) + "\n")
            sichere({"ema": ema.state_dict(), "art": m.art, "schritt": schritt}, lauf / f"netz-{schritt:06d}.pt")
            sichere({"netz": m.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "schritt": schritt}, lauf / "stand.pt")


if __name__ == "__main__":
    main()
