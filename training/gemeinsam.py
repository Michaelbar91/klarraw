"""Pfade und Kleinigkeiten, die alle Schritte brauchen. GPL-3.0-or-later."""
import hashlib
import os
from pathlib import Path

HIER = Path(__file__).resolve().parent
DATEN = Path(os.environ.get("KLAR_DATEN", HIER / "daten"))
ROH, KLEIN, ECHT = DATEN / "roh", DATEN / "sauber", DATEN / "echt"
GEWICHTE, LAEUFE = DATEN / "gewichte", DATEN / "laeufe"
WEISS = 60000  # Weiß des Sensors in den vorbereiteten Bildern; 65535 = im Original ausgebrannt


PRUEFEN = HIER / "pruefen.txt"  # Szenen, die auf jeden Fall nur geprüft werden, je Zeile eine


def zurueckgehalten(name):
    """Jede achte Szene wird nie trainiert, nur geprüft. Hängt allein am Namen der Szene; Reihen
    vom Stativ (reihe-MOTIV) sind wenige, dort entscheidet pruefen.txt."""
    szene = name.split("__")[0]
    if szene.startswith("reihe-"):
        return PRUEFEN.exists() and szene in PRUEFEN.read_text().split()
    return int(hashlib.sha256(szene.encode()).hexdigest(), 16) % 8 == 0


def netz(datei):
    """Welche Bauart es ist, steht in der Datei. -> Netz mit m.art"""
    import torch

    d = torch.load(datei, map_location="cpu", weights_only=True)
    art = d.get("art", "okeinla")
    if art == "greycard":
        from greycard import Greycard

        m = Greycard()
    else:
        from nafnet import NAFNet

        m = NAFNet(in_channels=4, funit=32)
    m.load_state_dict(d.get("ema", d))
    m.art = art
    return m


def rechne(m, x, ab):
    """Mosaik -> Bild, so wie KlarRaw die jeweilige Bauart einsetzt. ab: Rauschwerte n x 2 x 3."""
    if m.art == "greycard":
        from greycard import rechne as r

        return r(m, x, ab)
    from verlust import angleichen

    return angleichen(x, m(x))
