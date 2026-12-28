"""Aus einer perfekten Vorlage das machen, was die Kamera davon aufzeichnet. Läuft auf der Karte.

Rauschen nach Messungen an Sony A1, A1 II, A7R IV, A7C II und Samsung NX2000: Varianz = a * Pegel
+ b mit a = 1.0e-7 bis 4.2e-7 je ISO, Grundrauschen 2e-7 bis 9e-7 je ISO, mindestens 2e-4; etwas
weiter gefasst, damit auch andere Kameras hineinpassen."""
import math

import numpy as np
import torch
import torch.nn.functional as F

RAND = 16


def _zufall(n, von, bis, g, dev):
    return von + (bis - von) * torch.rand(n, 1, 1, 1, device=dev, generator=g)


def weich(x, sigma):
    """Gauß je Bild und Farbe; sigma: n x 3."""
    n, c, h, w = x.shape
    t = torch.arange(-6, 7, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma.reshape(-1, 1).clamp(min=0.05) ** 2))
    k = k / k.sum(1, keepdim=True)
    x = F.pad(x, (6, 6, 6, 6), "reflect").reshape(1, n * c, h + 12, w + 12)
    x = F.conv2d(x, k[:, None, None, :], groups=n * c)
    return F.conv2d(x, k[:, None, :, None], groups=n * c).reshape(n, c, h, w)


def lichtpunkte(x, wb, g, anteil=0.5, hoechstens=6):
    """Spiegelnde Lichter, Lampen, Lichterketten: klein, viel heller als der Rest, meist weiß."""
    n, _, h, w = x.shape
    dev = x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=g)  # noqa: E731
    yy, xx = torch.meshgrid(torch.arange(h, device=dev) + 0.0, torch.arange(w, device=dev) + 0.0, indexing="ij")
    an = (r(n, 1) < anteil) & (torch.arange(hoechstens, device=dev) < (1 + r(n, 1) * hoechstens).floor())
    cy, cx = r(n, hoechstens) * h, r(n, hoechstens) * w
    lang = 0.5 * 10 ** (r(n, hoechstens) * 0.9)  # 0.5 bis 4 Pixel
    schmal = lang * (0.4 + 0.6 * r(n, hoechstens))
    phi = r(n, hoechstens) * math.pi
    hell = 10 ** (-0.3 + 1.6 * r(n, hoechstens)) * an
    # drei Viertel fast weiß, der Rest richtig bunt: echte Farbe soll das Netz nicht ausräumen
    farbe = torch.where(r(n, hoechstens, 1) < 0.75, 1 + 0.2 * (r(n, hoechstens, 3) - 0.5), r(n, hoechstens, 3) ** 1.5 + 0.02)
    for i in range(hoechstens):
        s = lambda v: v[:, i, None, None]  # noqa: E731
        dy, dx = yy - s(cy), xx - s(cx)
        u = (dx * torch.cos(s(phi)) + dy * torch.sin(s(phi))) / s(lang)
        v = (dy * torch.cos(s(phi)) - dx * torch.sin(s(phi))) / s(schmal)
        d2 = u * u + v * v
        form = torch.exp(-(d2**1.5) / 2) + 0.004 / (1 + d2 / 9)  # Kern und schwacher Lichthof
        x = x + (s(hell) * form)[:, None] * farbe[:, i, :, None, None] / wb[:, :, None, None]
    return x


def mosaik(x):
    """RGB -> gepacktes RGGB."""
    return torch.stack([x[:, 0, ::2, ::2], x[:, 1, ::2, 1::2], x[:, 1, 1::2, ::2], x[:, 2, 1::2, 1::2]], 1)


class Dunkel:
    """Echtes Grundrauschen aus Aufnahmen mit Objektivdeckel (daten/dunkel): Streifen, warme Pixel und
    ungleichmäßiges Rauschen, wie es die Kamera wirklich macht."""

    def __init__(self, ordner, dev):
        self.b = []
        for p in sorted(ordner.glob("*.npz")):
            with np.load(p) as d:
                self.b.append((float(d["iso"]), torch.from_numpy(d["b"]).to(dev), float(d["je"])))

    def ziehe(self, n, h, w, rng):
        """-> Rauschen n x 4 x h x w (1 = Weiß), ISO n x 1 x 1 x 1"""
        aus, iso = [], []
        for _ in range(n):
            i, b, je = self.b[rng.integers(len(self.b))]
            y, x = rng.integers(b.shape[1] - h + 1), rng.integers(b.shape[2] - w + 1)
            f = math.exp(rng.uniform(-0.35, 0.35))  # auch etwas zwischen den Stufen
            aus.append(b[:, y : y + h, x : x + w].float() * (je * f))
            iso.append(i * f)
        return torch.stack(aus), torch.tensor(iso, device=aus[0].device).view(-1, 1, 1, 1)


def rauschen(x, iso, g, dunkel=None):
    """-> (Mosaik, Rauschwerte n x 2 x 3: Varianz = a * Pegel + b). dunkel: (Rauschen, welche Bilder)."""
    n, dev = x.shape[0], x.device
    a = iso * torch.exp(_zufall(n, math.log(1.0e-7), math.log(4.8e-7), g, dev))
    lese = torch.sqrt((iso * torch.exp(_zufall(n, math.log(1.7e-7), math.log(1.1e-6), g, dev))) ** 2 + _zufall(n, 1.5e-4, 6e-4, g, dev) ** 2)
    y = torch.poisson(x / a, generator=g) * a + lese * torch.randn(x.shape, device=dev, generator=g)
    zeile = 0.1 * lese * torch.randn(n, 1, x.shape[2], 1, device=dev, generator=g)
    y, b = y + zeile, (1.01 * lese**2).expand(n, 4, 1, 1)
    if dunkel is not None:
        d, ja = dunkel
        y = torch.where(ja, torch.poisson(x / a, generator=g) * a + d, y)
        b = torch.where(ja, d.clamp(-0.05, 0.05).var((2, 3), keepdim=True), b)
    b = b[..., 0, 0]
    b = torch.stack([b[:, 0], (b[:, 1] + b[:, 2]) / 2, b[:, 3]], 1)
    return y.clamp(max=1.0), torch.stack([a[:, :, 0, 0].expand(n, 3), b], 1)


_KURVE = {}


def _kurve(dev):
    """Sonys Tonkurve: 11 gespeicherte Bit -> 14 Bit, unten fein, oben grob."""
    if dev not in _KURVE:
        schritt = torch.ones(4095)
        for i, ab in enumerate((2000, 2600, 3225, 3525), 1):
            schritt[ab:] = 2**i
        _KURVE[dev] = torch.cat([torch.zeros(1), schritt.cumsum(0)])[::2].to(dev)
    return _KURVE[dev]


def komprimiert(x, g):
    """Sonys RAW-Kompression mit Verlust: je 16 Pixel einer Farbe in einer Zeile stehen nur der
    kleinste und der größte Wert genau da, der Rest in 7 Bit dazwischen. Neben einem hellen
    Punkt bleiben für dunkle Pixel nur grobe Stufen."""
    n, c, h, w = x.shape
    kurve = _kurve(x.device)
    ab = int(torch.randint(0, 16, (1,), device=x.device, generator=g))
    v = F.pad(x * 15871 + 512, (ab, (-w - ab) % 16, 0, 0), "replicate").contiguous()
    p = (torch.bucketize(v, (kurve[1:] + kurve[:-1]) / 2)).float().reshape(n, c, h, -1, 16)
    unten, oben = p.amin(-1, keepdim=True), p.amax(-1, keepdim=True)
    stufe = 2 ** (torch.floor(torch.log2((oben - unten).clamp(min=1))) - 6).clamp(0, 4)
    runden = 0.5 * (torch.rand(n, 1, 1, 1, 1, device=x.device, generator=g) < 0.5)
    q = unten + (torch.floor((p - unten) / stufe + runden)).clamp(max=127) * stufe
    q = torch.where(p == oben, oben, q).clamp(0, 2047).long()
    return (((kurve[q] - 512) / 15871).reshape(n, c, h, -1)[..., ab : ab + w]).clamp(max=1.0)


def aufnahme(szene, aus, wb, g, iso=None, punkte=0.5, sony=0.5, dunkel=None):
    """szene: n x 3 x h x w, 1 = Weiß des Sensors; aus: im Original ausgebrannt.
    -> (Mosaik mit Rauschen, Ziel, was zählt, Weißabgleich, Rauschwerte). Ziel ist die Szene, wie ein
    Sensor mit drei echten Farben je Pixel sie sähe: ausgebrannte Stellen eingeschlossen."""
    n, dev = szene.shape[0], szene.device
    # anderes Licht, andere Belichtung
    f = torch.exp2(torch.randn(n, 3, device=dev, generator=g) * 0.25)
    f[:, 1] = 1
    wb = wb / f
    hell = torch.where(_zufall(n, 0, 1, g, dev) < 0.25, _zufall(n, 1, 3.5, g, dev), _zufall(n, -4, 1, g, dev))
    x = szene * f[:, :, None, None] * torch.exp2(hell)
    x = lichtpunkte(x, wb, g, punkte)
    # Unschärfe des Objektivs vor dem Sensor, manchmal je Farbe etwas anders. Sie bleibt im Ziel:
    # das Netz soll nicht schärfen
    s = _zufall(n, 0, 1, g, dev)[..., 0, 0]
    s = torch.where(s < 0.3, torch.zeros_like(s), s) * torch.ones(n, 3, device=dev)
    s = s * (1 + 0.15 * torch.randn(n, 3, device=dev, generator=g) * (_zufall(n, 0, 1, g, dev)[..., 0, 0] < 0.3))
    x = weich(x, s)[..., RAND:-RAND, RAND:-RAND]
    ziel = x.clamp(0, 1)
    gilt = 1 - F.max_pool2d(aus, 9, 1, 4)[..., RAND:-RAND, RAND:-RAND]
    if iso is None:
        iso = torch.exp(_zufall(n, math.log(64), math.log(64000), g, dev))
        iso = torch.where(_zufall(n, 0, 1, g, dev) < 0.3, _zufall(n, 64, 500, g, dev), iso)
    else:
        iso = torch.full((n, 1, 1, 1), float(iso), device=dev)
    if dunkel is not None:
        d, iso_d = dunkel
        ja = _zufall(n, 0, 1, g, dev) < 0.5
        iso, dunkel = torch.where(ja, iso_d, iso), (d, ja)
    roh, ab = rauschen(mosaik(ziel), iso, g, dunkel)
    roh = torch.where(_zufall(n, 0, 1, g, dev) < sony, komprimiert(roh, g), roh)
    # KlarRaw schätzt die Rauschwerte aus dem Bild und trifft sie nie genau
    ab = ab * torch.exp(0.12 * torch.randn(n, 2, 1, device=dev, generator=g) + 0.05 * torch.randn(n, 2, 3, device=dev, generator=g))
    # und hält das Grundrauschen im hellen Bild oft für null, der Rest steckt dann in a
    null = torch.rand(n, 1, device=dev, generator=g) < 0.15
    ab = torch.stack([ab[:, 0] + null * ab[:, 1] / ziel.mean((2, 3)).clamp(min=0.02), ab[:, 1] * ~null], 1)
    return roh, ziel, gilt, wb, ab
