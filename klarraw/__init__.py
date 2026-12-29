"""KlarRaw: RAW-Dateien stapelweise mit freien KI-Modellen entrauschen. GPL-3.0-or-later."""

import os

# ONNX Runtime would report its use to Microsoft; it reads this when it is loaded
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.11.1"
