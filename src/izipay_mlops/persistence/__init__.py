"""Módulo de serialización dual (UBJSON + Joblib), registro champion/challenger y MinIO."""

from izipay_mlops.persistence.joblib_manager import ModelArtifactBundle, load_model_bundle, save_model_bundle
from izipay_mlops.persistence.minio_model_store import MinioModelStore
from izipay_mlops.persistence.model_registry import ModelRegistry

__all__ = [
    "ModelArtifactBundle",
    "save_model_bundle",
    "load_model_bundle",
    "ModelRegistry",
    "MinioModelStore",
]
