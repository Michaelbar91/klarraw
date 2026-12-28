"""Benchmark: jedes geladene Modell auf jedem Gerät. Je Kachel gemessen, auf ganze Bilder hochgerechnet."""

import gc

from . import devices, engines, models, upscale

PICTURE = 50e6  # pixels of the picture the times are given for


def tile(model, kind):
    """-> (what one tile feeds the network, the pixels of the picture it finishes)"""
    if model in models.UPSCALERS:
        return (1, 3, upscale.TILE, upscale.TILE), upscale.STEP**2
    return engines.TILES[models.MODELS[model]["engine"], kind]


def plan(xtrans=False, enlarge=False):
    """[(model, kind)] of what is loaded."""
    todo = [(m, k) for m in models.MODELS for k in (("bayer", "xtrans") if xtrans else ("bayer",))]
    todo += [(m, "x2") for m in models.UPSCALERS] if enlarge else []
    seen, out = set(), []
    for m, k in todo:
        file = models.ALL[m][k]
        if all(models.have(f) for f in models.files_of(m, k)) and file not in seen:
            seen.add(file)  # two models may share the network for X-Trans
            out.append((m, k))
    return out


def label(model, kind):
    return models.ALL[model]["name"] + {"bayer": "", "xtrans": " (X-Trans)", "x2": " (Vergrößern)"}[kind]


def run(items, threads, stop):
    """Measure every item {model, kind, device} and note the result in it."""
    for i in items:
        if stop():
            i["state"] = "abgebrochen"
            continue
        i["state"] = "läuft"
        shape, pixels = tile(i["model"], i["kind"])
        try:
            r = devices.measure(models.weights(i["model"], i["kind"]), shape, i["device"], threads, stop=stop)
        except Exception as e:  # noqa: BLE001 - one device failing must not end the rest
            r = {"seconds": None, "problem": devices.short(e), "off": None, "prepare": None}
        gc.collect()  # the network's memory before the next one comes
        if stop():
            i["state"] = "abgebrochen"
            continue
        i.update(r, state="fertig" if r["seconds"] else "Fehler", progress=1)
        if r["seconds"]:
            i["picture"] = round(r["seconds"] * PICTURE / pixels, 1)


def text(state, version):
    """The result as lines to pass on."""
    lines = [f"KlarRaw {version}, Benchmark", *(f"{d['name']}: {d['note']}" for d in state["devices"] if d["note"] and d["id"] != "max")]
    lines += ["Sekunden je 50-MP-Bild, nur das Netz (in Klammern je Kachel; Abweichung von der CPU)", ""]
    for i in state["items"]:
        if i.get("picture"):
            off = "" if i["off"] is None else f"; {i['off']:.2%}"
            what = f"{i['picture']:.0f} s ({i['seconds']} s{off})"
        else:
            what = i.get("problem") or i["state"]
        lines.append(f"{i['name']} | {devices.NAMES[i['device']]} | {what}")
    return "\n".join(lines)
