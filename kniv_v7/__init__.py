"""kniv: one English encoder for linguistic analysis and knowledge extraction.
See ``runtime.Kniv``."""
from .runtime import Kniv, OnnxBackend, windows

__all__ = ["Kniv", "OnnxBackend", "windows"]
