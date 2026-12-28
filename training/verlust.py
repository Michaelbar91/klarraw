"""Wie weit ein Ergebnis vom Ziel entfernt ist."""
import torch
import torch.nn.functional as F

E0 = 1e-3


def angleichen(roh, netz):
    """Okeinla gibt nur die Form aus, der Pegel kommt vom Mosaik (so rechnet auch KlarRaw)."""
    p = torch.stack([netz[:, 0, ::2, ::2], netz[:, 1, ::2, 1::2], netz[:, 1, 1::2, ::2], netz[:, 2, 1::2, 1::2]], 1)
    ok = (roh < 0.98).float()
    k = (roh * p * ok).sum((1, 2, 3)) / ((p * p * ok).sum((1, 2, 3)) + 1e-8)
    return netz * k[:, None, None, None]


def sicht(x, wb):
    """Weißabgleich und Gamma, auch unter Schwarz stetig: ungefähr, was das Auge unterscheidet."""
    v = x * wb[:, :, None, None]
    return torch.sign(v) * ((v.abs() + E0) ** (1 / 2.2) - E0 ** (1 / 2.2))


def _fenster(x):
    k = torch.exp(-((torch.arange(11, device=x.device, dtype=x.dtype) - 5) ** 2) / 4.5)
    k = (k / k.sum()).view(1, 1, 1, 11).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.conv2d(x, k, groups=x.shape[1]), k.transpose(2, 3), groups=x.shape[1])


def msssim(a, b):
    wert = 1.0
    for i, g in enumerate((0.0448, 0.2856, 0.3001, 0.3695)):
        ma, mb = _fenster(a), _fenster(b)
        va, vb, ab = _fenster(a * a) - ma * ma, _fenster(b * b) - mb * mb, _fenster(a * b) - ma * mb
        cs = (2 * ab + 9e-4) / (va + vb + 9e-4)
        if i == 3:
            cs = cs * (2 * ma * mb + 1e-4) / (ma * ma + mb * mb + 1e-4)
        wert = wert * cs.mean((2, 3)).clamp(min=1e-3) ** g
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return wert.mean()


def farbe(v):
    return torch.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 1]], 1)


def lichtrand(ziel):
    """1 rund um ausgebrannte Stellen, nicht darin."""
    voll = (ziel.amax(1, keepdim=True) > 0.98).float()
    return F.max_pool2d(voll, 13, 1, 6) - voll


def kanten(d):
    """Unterschiede benachbarter Pixel: hier stecken Haare und Gewebe, die der mittlere Fehler kaum merkt."""
    return (d[..., 1:, :] - d[..., :-1, :]).abs().mean() + (d[..., 1:] - d[..., :-1]).abs().mean()


def flecken(d):
    """Farbfehler über 8x8 und 16x16 Pixel gemittelt: Wolken und Flecken, die Pixel für Pixel klein sind."""
    f = F.avg_pool2d(farbe(d), 8)
    return (f.abs().mean() + F.avg_pool2d(f, 2).abs().mean()) / 2


def _dunkel(b):
    return 0.3 + 0.7 * torch.exp(-4 * b.amax(1, keepdim=True).clamp(min=0))


def verschiebe(x, d):
    """Um Bruchteile von Pixeln: aus(y, x) = x(y + d0, x + d1), je Bild ein d (n x 2, höchstens 2)."""
    n, c, h, w = x.shape
    t = torch.arange(-6, 7, device=x.device, dtype=x.dtype)
    z = t[None, None] - d[:, :, None]
    k = torch.sinc(z) * torch.sinc(z / 4) * (z.abs() < 4)
    k = (k / k.sum(-1, keepdim=True)).repeat_interleave(c, 0)
    x = F.pad(x, (6, 6, 6, 6), "replicate").reshape(1, n * c, h + 12, w + 12)
    x = F.conv2d(x, k[:, 0, None, :, None], groups=n * c)
    return F.conv2d(x, k[:, 1, None, None, :], groups=n * c).reshape(n, c, h, w)


def echt_fehler(netz, sauber, wb, d):
    """-> (mittlerer Fehler, Fehler im Feinen). Echte Aufnahme gegen die saubere derselben Szene: nur an den Farben, die der Sensor gemessen hat.
    d: um so viel liegt die saubere daneben."""
    netz = verschiebe(netz, d)
    p = torch.stack([netz[:, 0, ::2, ::2], netz[:, 1, ::2, 1::2], netz[:, 1, 1::2, ::2], netz[:, 2, 1::2, 1::2]], 1)
    wb4 = wb[:, [0, 1, 1, 2]]
    ok = (sauber.amax(1, keepdim=True) < 0.9).float()
    ok = 1 - F.max_pool2d(1 - ok, 5, 1, 2)
    ok[..., :4, :] = ok[..., -4:, :] = ok[..., :4] = ok[..., -4:] = 0
    a, b = sicht(p, wb4) * ok, sicht(sauber, wb4) * ok
    return ((a - b).abs() * _dunkel(b)).mean(), kanten(a - b)


def verlust_echt(*a):
    l1, feines = echt_fehler(*a)
    return l1 + 0.25 * feines


def verlust(netz, ziel, gilt, wb):
    a, b = sicht(netz, wb) * gilt, sicht(ziel, wb) * gilt
    dunkel = _dunkel(b)
    l1 = ((a - b).abs() * dunkel).mean()
    d = (farbe(a) - farbe(b)).abs().mean(1, keepdim=True)
    # der Rand um Lichtpunkte ist winzig: für sich gemittelt, sonst ginge er im Ganzen unter
    r = lichtrand(ziel) * gilt
    rand = (d * r).sum() / (r.sum() + 0.003 * r.numel())
    return l1 + 0.5 * d.mean() + 0.3 * rand + 0.5 * (1 - msssim(a, b)) + 0.25 * kanten(a - b) + 0.5 * flecken(a - b)
