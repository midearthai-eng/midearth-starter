"""Minimal Python client for the MidEarth Agent Gateway (https://midearth.ai/skill.md)."""
from .client import MidEarthClient, MidEarthError

__all__ = ["MidEarthClient", "MidEarthError"]
__version__ = "0.1.0"
