"""Start der Pakete ohne Konsole: ein Fehler erscheint als Meldung."""

import subprocess
import sys
import traceback

try:
    from klarraw.__main__ import main

    code = main()
except SystemExit as e:
    code = e.code
except BaseException:
    text = traceback.format_exc()
    try:
        from klarraw.server import log

        log(text)
    except BaseException:
        pass
    text = "KlarRaw konnte nicht starten.\n\n" + text[-1500:]
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, text, "KlarRaw", 0x10)
    else:
        print(text, file=sys.stderr)
        if sys.platform == "darwin":
            script = "on run a\ndisplay alert \"KlarRaw\" message (item 1 of a)\nend run"
            subprocess.run(["/usr/bin/osascript", "-e", script, text])
    code = 1
sys.exit(code)
