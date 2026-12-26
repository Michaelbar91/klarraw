"""Start von KlarRaw unter Windows, ohne Konsole: ein Fehler erscheint als Meldung."""

import ctypes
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
    ctypes.windll.user32.MessageBoxW(0, "KlarRaw konnte nicht starten.\n\n" + text[-1500:], "KlarRaw", 0x10)
    code = 1
sys.exit(code)
