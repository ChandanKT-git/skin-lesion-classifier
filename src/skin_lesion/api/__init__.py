"""HTTP adapter for the existing DermaAI authentication, inference, and persistence services."""

from .main import create_app

__all__ = ["create_app"]
