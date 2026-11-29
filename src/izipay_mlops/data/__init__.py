"""Módulo de ingesta, validación, preprocesamiento, EDA y generación sintética de datos."""

from izipay_mlops.data.eda import run_eda
from izipay_mlops.data.ingestion import (
    LocalParquetRepository,
    MinioParquetRepository,
    ParquetRepository,
    build_repository,
    ingest_data,
)
from izipay_mlops.data.minio_client import MinioStorage
from izipay_mlops.data.preprocessing import TabularPreprocessor, preprocess_dataframe
from izipay_mlops.data.synthetic import generate_synthetic_silver_dataset
from izipay_mlops.data.validation import validate_dataset

__all__ = [
    "MinioStorage",
    "ParquetRepository",
    "LocalParquetRepository",
    "MinioParquetRepository",
    "build_repository",
    "ingest_data",
    "validate_dataset",
    "TabularPreprocessor",
    "preprocess_dataframe",
    "run_eda",
    "generate_synthetic_silver_dataset",
]
