"""Ingesta intercambiable de datasets Parquet (Repository + Factory Pattern)."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from izipay_mlops.data.minio_client import MinioStorage
from izipay_mlops.exceptions import DataIngestionError
from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle

logger = get_logger("data.ingestion")


class ParquetRepository(ABC):
    """Interfaz común para repositorios de ingesta de archivos Parquet."""

    @abstractmethod
    def fetch(self, destination: Path) -> Path:
        """Obtiene el archivo Parquet y lo deposita en `destination`."""

    def load_dataframe(self, destination: Path) -> pd.DataFrame:
        local_file = self.fetch(destination)
        try:
            df = pd.read_parquet(local_file)
            logger.info(
                "Dataset Parquet cargado desde %s (%d filas, %d columnas)",
                local_file,
                len(df),
                len(df.columns),
            )
            return df
        except Exception as exc:
            raise DataIngestionError(f"Error leyendo Parquet {local_file}: {exc}") from exc


class LocalParquetRepository(ParquetRepository):
    """Repositorio de lectura desde archivo Parquet local."""

    def __init__(self, source_path: Path) -> None:
        self.source_path = source_path

    def fetch(self, destination: Path) -> Path:
        if not self.source_path.exists():
            raise DataIngestionError(
                f"Archivo Parquet local no encontrado: {self.source_path}. "
                "Ejecute `python main.py seed` para generar datos sintéticos o configure MinIO."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if self.source_path.resolve() != destination.resolve():
            shutil.copy2(self.source_path, destination)
            logger.info("Copiado Parquet local %s -> %s", self.source_path, destination)
        return destination


class MinioParquetRepository(ParquetRepository):
    """Repositorio de descarga desde la capa Silver en MinIO."""

    def __init__(self, storage: MinioStorage, object_key: str) -> None:
        self.storage = storage
        self.object_key = object_key

    def fetch(self, destination: Path) -> Path:
        return self.storage.download_file(self.object_key, destination)


def build_repository(settings: SettingsBundle) -> ParquetRepository:
    """Factory que construye el repositorio según `config.data.source`."""
    source = settings.config.data.source.lower()
    if source == "local":
        local_path = settings.resolve_path(settings.config.data.local_path)
        return LocalParquetRepository(source_path=local_path)
    if source == "minio":
        storage = MinioStorage.from_env(
            env=settings.env,
            bucket=settings.config.data.minio.bucket,
        )
        return MinioParquetRepository(
            storage=storage,
            object_key=settings.config.data.minio.silver_key,
        )
    raise DataIngestionError(f"Fuente de datos no soportada: {source}")


def ingest_data(
    settings: SettingsBundle,
    repository: ParquetRepository | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Ejecuta la ingesta y persiste una copia de trabajo en `datasets/raw/`."""
    repo = repository or build_repository(settings)
    dest = settings.resolve_path(settings.config.data.raw_output_path)
    df = repo.load_dataframe(dest)
    return df, dest
