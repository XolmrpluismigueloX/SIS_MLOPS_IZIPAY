"""Job ETL Medallion en Apache Spark (PySpark) aislado para el Proyecto Izipay.

Lee `bronze/train_transaction.csv` desde MinIO (`http://minio:9000`), ejecuta limpieza,
ingeniería de variables y agregaciones Gold KPIs con Spark DataFrame API (Parquet Snappy),
y publica resultados en rutas separadas (`silver/spark/` y `gold/spark/`) sin sobrescribir
ningún artefacto productivo de Apache Airflow ni de `izipay-mlops`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

SILVER_COLUMNS = [
    "TransactionID",
    "TransactionDT",
    "isFraud",
    "TransactionAmt",
    "log_TransactionAmt",
    "hora_sin",
    "hora_cos",
    "is_high_ticket_200",
    "ProductCD",
    "card1",
    "card2",
    "card4",
    "card6",
    "addr1",
    "C1",
    "C2",
    "C4",
    "C5",
    "C6",
    "C7",
    "C8",
    "C9",
    "C10",
    "C11",
    "C12",
    "C13",
    "C14",
    "D1",
    "D2",
    "D3",
    "D4",
    "D10",
    "D15",
]


def _build_s3_client() -> tuple[Any, str]:
    endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    access_key = os.getenv("MINIO_ACCESS_KEY", "")
    secret_key = os.getenv("MINIO_SECRET_KEY", "")
    bucket = os.getenv("MINIO_BUCKET", "programacion-ciencia-datos-g3")
    region = os.getenv("MINIO_REGION", "us-east-1")
    secure = os.getenv("MINIO_SECURE", "false").lower() == "true"

    client = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region,
        use_ssl=secure,
        config=Config(signature_version="s3v4", retries={"max_attempts": 3}),
    )
    return client, bucket


def _upload_parquet_dir(client: Any, bucket: str, local_dir: Path, prefix: str) -> list[str]:
    uploaded: list[str] = []
    for file_path in sorted(local_dir.glob("*.parquet")):
        key = f"{prefix.strip('/')}/{file_path.name}"
        client.upload_file(str(file_path), bucket, key)
        uploaded.append(f"s3://{bucket}/{key}")
    return uploaded


def main() -> None:
    t0 = time.perf_counter()
    work_dir = Path("/tmp/izipay_spark_medallion")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    s3, bucket = _build_s3_client()
    bronze_key = os.getenv("SPARK_BRONZE_KEY", "bronze/train_transaction.csv")
    local_bronze = work_dir / "train_transaction.csv"

    print(f"[Spark ETL] Descargando s3://{bucket}/{bronze_key} -> {local_bronze}")
    s3.download_file(bucket, bronze_key, str(local_bronze))

    spark = (
        SparkSession.builder.appName("IzipayMedallionPySparkETL")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    try:
        print(f"[Spark ETL] Apache Spark v{spark.version} iniciado. Leyendo Bronze CSV...")
        df_bronze = spark.read.option("header", "true").option("inferSchema", "false").csv(str(local_bronze))
        bronze_rows = df_bronze.count()
        bronze_cols = len(df_bronze.columns)

        # Transformaciones Bronze -> Silver con Spark DataFrame API
        two_pi_over_24 = 2.0 * math.pi / 24.0
        df_silver = (
            df_bronze.dropDuplicates(["TransactionID"])
            .withColumn("TransactionID", F.col("TransactionID").cast(IntegerType()))
            .withColumn("TransactionDT", F.col("TransactionDT").cast(DoubleType()))
            .withColumn("isFraud", F.col("isFraud").cast(IntegerType()))
            .withColumn("TransactionAmt", F.greatest(F.col("TransactionAmt").cast(DoubleType()), F.lit(0.0)))
            .filter(F.col("isFraud").isNotNull() & F.col("TransactionDT").isNotNull())
            .withColumn("log_TransactionAmt", F.log1p(F.col("TransactionAmt")))
            .withColumn("hour_of_day", F.floor((F.col("TransactionDT") % F.lit(86400.0)) / F.lit(3600.0)))
            .withColumn("hora_sin", F.sin(F.col("hour_of_day") * F.lit(two_pi_over_24)))
            .withColumn("hora_cos", F.cos(F.col("hour_of_day") * F.lit(two_pi_over_24)))
            .withColumn(
                "is_high_ticket_200",
                F.when(F.col("TransactionAmt") > F.lit(200.0), F.lit(1)).otherwise(F.lit(0)),
            )
        )

        # Castear numéricas C*, D*, card1/2, addr1 si existen en Bronze
        numeric_extras = [
            "card1", "card2", "addr1",
            "C1", "C2", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
            "D1", "D2", "D3", "D4", "D10", "D15",
        ]
        for col_name in numeric_extras:
            if col_name in df_silver.columns:
                df_silver = df_silver.withColumn(col_name, F.col(col_name).cast(DoubleType()))

        available_silver_cols = [c for c in SILVER_COLUMNS if c in df_silver.columns]
        df_silver_out = df_silver.select(*available_silver_cols).orderBy("TransactionDT")
        df_silver_out.cache()

        silver_rows = df_silver_out.count()
        fraud_count = df_silver_out.filter(F.col("isFraud") == 1).count()
        fraud_rate = round(fraud_count / max(silver_rows, 1), 6)

        # Persistir Silver Parquet Snappy localmente y subir a MinIO silver/spark/
        silver_dir = work_dir / "silver_parquet"
        df_silver_out.coalesce(1).write.mode("overwrite").parquet(str(silver_dir))
        silver_uris = _upload_parquet_dir(s3, bucket, silver_dir, "silver/spark/transactions_silver_spark")

        # Agregaciones Gold KPIs en Spark
        kpi_product = (
            df_silver_out.groupBy("ProductCD")
            .agg(
                F.count("*").alias("tx_count"),
                F.sum("isFraud").alias("fraud_count"),
                F.round(F.avg("isFraud"), 6).alias("fraud_rate"),
                F.round(F.avg("TransactionAmt"), 2).alias("avg_amount"),
            )
            .orderBy(F.desc("fraud_rate"))
        )
        kpi_card4 = (
            df_silver_out.groupBy("card4")
            .agg(
                F.count("*").alias("tx_count"),
                F.sum("isFraud").alias("fraud_count"),
                F.round(F.avg("isFraud"), 6).alias("fraud_rate"),
                F.round(F.avg("TransactionAmt"), 2).alias("avg_amount"),
            )
            .orderBy(F.desc("fraud_rate"))
        )

        gold_prod_dir = work_dir / "gold_product"
        gold_card_dir = work_dir / "gold_card4"
        kpi_product.coalesce(1).write.mode("overwrite").parquet(str(gold_prod_dir))
        kpi_card4.coalesce(1).write.mode("overwrite").parquet(str(gold_card_dir))

        gold_uris = (
            _upload_parquet_dir(s3, bucket, gold_prod_dir, "gold/spark/kpi_by_product")
            + _upload_parquet_dir(s3, bucket, gold_card_dir, "gold/spark/kpi_by_card4")
        )

        elapsed_s = round(time.perf_counter() - t0, 2)
        report = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
            "engine": f"Apache Spark {spark.version} (PySpark)",
            "bronze_source": f"s3://{bucket}/{bronze_key}",
            "bronze_rows": int(bronze_rows),
            "bronze_columns": int(bronze_cols),
            "silver_rows": int(silver_rows),
            "silver_columns": len(available_silver_cols),
            "fraud_count": int(fraud_count),
            "fraud_rate": fraud_rate,
            "duration_seconds": elapsed_s,
            "silver_outputs": silver_uris,
            "gold_outputs": gold_uris,
            "kpi_by_product_preview": [row.asDict() for row in kpi_product.collect()],
        }

        report_dir = Path("/app/reports/evaluation")
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "spark_etl_report.json"
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

        print(
            f"[Spark ETL] COMPLETADO en {elapsed_s}s | Bronze={bronze_rows:,} -> "
            f"Silver={silver_rows:,} ({len(available_silver_cols)} cols, fraude={fraud_rate:.2%}) | "
            f"Reporte: {report_path}"
        )
    finally:
        spark.stop()
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
