"""Adaptador para MinIO (S3 compatible) usando boto3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError

from izipay_mlops.exceptions import DataIngestionError
from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import EnvSettings

logger = get_logger("data.minio_client")


class MinioStorage:
    """Adaptador S3/MinIO para descarga y subida de artefactos Parquet, modelos y auditorías."""

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "us-east-1",
        secure: bool = False,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            use_ssl=secure,
            config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
        )

    @classmethod
    def from_env(cls, env: EnvSettings, bucket: str) -> MinioStorage:
        return cls(
            endpoint_url=env.minio_endpoint,
            access_key=env.minio_access_key,
            secret_key=env.minio_secret_key,
            bucket=bucket,
            region=env.minio_region,
            secure=env.minio_secure,
        )

    def download_file(self, object_key: str, destination: Path) -> Path:
        """Descarga un objeto de MinIO hacia una ruta local."""
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            logger.info("Descargando s3://%s/%s -> %s", self.bucket, object_key, destination)
            self._client.download_file(self.bucket, object_key, str(destination))
            return destination
        except (BotoCoreError, ClientError, OSError) as exc:
            raise DataIngestionError(
                f"No se pudo descargar s3://{self.bucket}/{object_key}: {exc}"
            ) from exc

    def upload_file(self, local_path: Path, object_key: str) -> str:
        """Sube un archivo local hacia MinIO."""
        if not local_path.exists():
            raise DataIngestionError(f"Archivo local no encontrado para subir: {local_path}")
        try:
            logger.info("Subiendo %s -> s3://%s/%s", local_path, self.bucket, object_key)
            self._client.upload_file(str(local_path), self.bucket, object_key)
            return f"s3://{self.bucket}/{object_key}"
        except (BotoCoreError, ClientError, OSError) as exc:
            raise DataIngestionError(
                f"No se pudo subir {local_path} a s3://{self.bucket}/{object_key}: {exc}"
            ) from exc

    def upload_json(self, payload: dict[str, Any], object_key: str) -> str:
        """Serializa y sube un objeto JSON directamente a MinIO."""
        body = json.dumps(payload, indent=2, ensure_ascii=False, default=str).encode("utf-8")
        try:
            logger.info("Subiendo JSON a s3://%s/%s", self.bucket, object_key)
            self._client.put_object(
                Bucket=self.bucket,
                Key=object_key,
                Body=body,
                ContentType="application/json",
            )
            return f"s3://{self.bucket}/{object_key}"
        except (BotoCoreError, ClientError) as exc:
            raise DataIngestionError(
                f"No se pudo subir JSON a s3://{self.bucket}/{object_key}: {exc}"
            ) from exc

    def object_exists(self, object_key: str) -> bool:
        """Verifica si un objeto existe en el bucket configurado."""
        try:
            self._client.head_object(Bucket=self.bucket, Key=object_key)
            return True
        except ClientError:
            return False
