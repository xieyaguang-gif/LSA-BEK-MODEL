"""Compatibility re-export; canonical backend lives in llsa.linalg.pardiso."""
from ..linalg.pardiso import PardisoBackend

__all__ = ["PardisoBackend"]
