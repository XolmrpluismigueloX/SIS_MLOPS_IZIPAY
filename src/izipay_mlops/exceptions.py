"""Excepciones de dominio para el sistema izipay-mlops."""

from __future__ import annotations


class IzipayMLOpsError(Exception):
    """Excepción base de dominio para izipay-mlops."""


class ConfigurationError(IzipayMLOpsError):
    """Error al cargar o validar la configuración del proyecto."""


class DataIngestionError(IzipayMLOpsError):
    """Error durante la ingesta de datos desde MinIO o almacenamiento local."""


class DataValidationError(IzipayMLOpsError):
    """Error cuando el dataset incumple reglas críticas de calidad o esquema."""


class FeatureEngineeringError(IzipayMLOpsError):
    """Error durante la generación o transformación de características."""


class ModelTrainingError(IzipayMLOpsError):
    """Error durante el entrenamiento, validación u optimización del modelo."""


class ModelPersistenceError(IzipayMLOpsError):
    """Error al serializar, cargar o registrar artefactos del modelo."""


class InferenceError(IzipayMLOpsError):
    """Error durante el scoring de transacciones (batch o tiempo real)."""


class MonitoringError(IzipayMLOpsError):
    """Error en el cálculo de drift, degradación o envío de alertas a n8n."""
