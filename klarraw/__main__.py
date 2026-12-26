"""`python -m klarraw`: Oberflaeche starten; mit Ordner oder Dateien: direkt verarbeiten."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path


def open_window(url):
    """Edge as a plain app window where there is one, else the default browser."""
    if sys.platform == "win32":
        for base in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            exe = Path(os.environ.get(base, "")) / "Microsoft/Edge/Application/msedge.exe"
            if exe.is_file():
                try:
                    subprocess.Popen([str(exe), f"--app={url}", "--window-size=1400,900"])
                    return
                except OSError:
                    break
    webbrowser.open(url)


def already_running(port):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return json.load(r).get("app") == "klarraw"
    except (OSError, ValueError):
        return False


def main():
    from . import devices, engines, models, pipeline, server, sharpen

    ap = argparse.ArgumentParser(prog="klarraw")
    ap.add_argument("paths", nargs="*", help="RAW-Dateien oder Ordner; ohne: Oberfläche")
    ap.add_argument("--out", help="Zielordner")
    ap.add_argument("--model", default="auto", choices=["auto", *models.MODELS])
    ap.add_argument("--luma", type=int, help="0 bis 100; ohne: nach ISO")
    ap.add_argument("--chroma", type=int, default=100)
    ap.add_argument("--sharpen", default="standard", choices=list(sharpen.LEVELS))
    ap.add_argument("--no-lens", action="store_true", help="Objektivfehler nicht korrigieren")
    ap.add_argument("--jpeg", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=list(devices.NAMES))
    ap.add_argument("--fetch", action="store_true", help="fehlende Modelle laden")
    ap.add_argument("--host", default=os.environ.get("KLARRAW_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("KLARRAW_PORT", 8750)))
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()

    if a.fetch:
        for m in ["okeinla", "greycard-best"] if a.model == "auto" else [a.model]:
            models.fetch(m)
    if a.paths:
        st = pipeline.Settings.of(
            {"model": a.model, "auto_strength": a.luma is None, "luma": 100 if a.luma is None else a.luma,
             "chroma": a.chroma, "sharpen": a.sharpen, "lens": not a.no_lens, "jpeg": a.jpeg, "threads": a.threads, "device": a.device}
        )  # fmt: skip
        bad = 0
        for p in map(Path, a.paths):
            for f in server.raws_in(p) if p.is_dir() else [p]:
                dst = Path(a.out or f.parent / "KlarRaw") / f"{f.stem}-KlarRaw.dng"
                try:
                    r = pipeline.process(f, dst, st)
                    print(f"{f.name}: {r['model']} ({devices.NAMES[r['device']]}), {r['seconds']} s -> {dst}", flush=True)
                    if r["problem"]:
                        print(r["problem"], file=sys.stderr, flush=True)
                except (engines.Stopped, Exception) as e:
                    bad += 1
                    print(f"{f.name}: {e}", file=sys.stderr, flush=True)
        return 1 if bad else 0
    if a.fetch:
        return 0

    local = a.host == "127.0.0.1"
    if local and already_running(a.port) and not a.no_window:
        open_window(f"http://127.0.0.1:{a.port}/")
        return 0
    srv = server.make(a.host, a.port)
    url = f"http://127.0.0.1:{srv.server_port}/"
    print(f"KlarRaw läuft unter {url}" if local else f"KlarRaw läuft auf Port {srv.server_port}", flush=True)
    if local and not a.no_window:
        threading.Timer(0.3, open_window, (url,)).start()
        server.quit_when_abandoned()
    if not local:
        signal.signal(signal.SIGTERM, server.finish)
        server.free_when_idle()
    server.WATCH.resume()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
