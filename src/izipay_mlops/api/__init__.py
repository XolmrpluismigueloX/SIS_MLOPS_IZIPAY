"""Servicio REST FastAPI para scoring en tiempo real de fraude Izipay."""

from izipay_mlops.api.main import app, create_app

__all__ = ["app", "create_app"]
