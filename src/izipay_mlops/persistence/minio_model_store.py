"""Adaptador MinIO para publicación y descarga del modelo champion."""

from __future__ import annotations

from pathlib import Path

from izipay_mlops.data.minio_client import MinioStorage
from izipay_mlops.logging_config import get_logger

logger = get_logger("persistence.minio_model_store")


class MinioModelStore:
    """Publica y descarga `xgb_model.ubj`, `model_bundle.joblib` y `metadata.json` en MinIO."""

    ARTIFACT_FILES = ("xgb_model.ubj", "model_bundle.joblib", "metadata.json")

    def __init__(self, storage: MinioStorage, models_prefix: str = "models/champion") -> None:
        self.storage = storage
        self.models_prefix = models_prefix.strip("/")

    def upload_champion(self, version_dir: Path) -> dict[str, str]:
        uploaded: dict[str, str] = {}
        for filename in self.ARTIFACT_FILES:
            local_file = version_dir / filename
            if local_file.exists():
                key = f"{self.models_prefix}/{filename}"
                uploaded[filename] = self.storage.upload_file(local_file, key)
        logger.info("Artefactos champion publicados en MinIO: %s", list(uploaded.keys()))
        return uploaded

    def download_champion(self, destination_dir: Path) -> Path:
        destination_dir.mkdir(parents=True, exist_ok=True)
        for filename in self.ARTIFACT_FILES:
            key = f"{self.models_prefix}/{filename}"
            self.storage.download_file(key, destination_dir / filename)
        logger.info("Artefactos champion descargados desde MinIO hacia %s", destination_dir)
        return destination_dir
