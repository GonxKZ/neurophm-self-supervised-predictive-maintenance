"""Bearing diagnosis and prognosis from vibration, learned mostly without labels."""

import os

__version__ = "0.1.0.dev0"

# ONNX Runtime reports its use to Microsoft, with the path of the program, unless it finds this when it is imported
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
