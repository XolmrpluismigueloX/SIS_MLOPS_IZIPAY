"""Configuración tipada del proyecto combinando YAML versionado y secretos en `.env`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from izipay_mlops.exceptions import ConfigurationError


class MinioConfig(BaseModel):
    bucket: str = "programacion-ciencia-datos-g3"
    silver_key: str = "silver/transactions_silver.parquet"
    models_prefix: str = "models/champion"
    audit_prefix: str = "gold/audit_logs"


class DataConfig(BaseModel):
    source: Literal["minio", "local"] = "local"
    local_path: str = "datasets/raw/transactions_silver.parquet"
    raw_output_path: str = "datasets/raw/transactions_silver.parquet"
    interim_output_path: str = "datasets/interim/transactions_clean.parquet"
    processed_dir: str = "datasets/processed"
    minio: MinioConfig = Field(default_factory=MinioConfig)


class SchemaConfig(BaseModel):
    id_column: str = "TransactionID"
    time_column: str = "TransactionDT"
    target_column: str = "isFraud"
    amount_column: str = "TransactionAmt"
    log_amount_column: str = "log_TransactionAmt"
    required_columns: list[str] = Field(
        default_factory=lambda: ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt"]
    )
    categorical_columns: list[str] = Field(
        default_factory=lambda: ["ProductCD", "card4", "card6"]
    )
    numeric_columns: list[str] = Field(default_factory=list)
    excluded_columns: list[str] = Field(
        default_factory=lambda: ["TransactionID", "isFraud", "TransactionDT"]
    )


class ValidationConfig(BaseModel):
    expected_fraud_rate_min: float = 0.005
    expected_fraud_rate_max: float = 0.15
    max_missing_ratio_warning: float = 0.50
    report_dir: str = "reports/validation"


class EDAConfig(BaseModel):
    report_dir: str = "reports/eda"
    max_sample_plot: int = 50000


class FeaturesConfig(BaseModel):
    high_ticket_threshold: float = 200.0
    enable_card1_ratio: bool = True
    enable_amount_hour_interaction: bool = True
    enable_c_sum_features: bool = True


class TrainingConfig(BaseModel):
    algorithm: str = "xgboost_classifier"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    early_stopping_rounds: int = 50
    n_jobs: int = -1
    shap_max_samples: int = 1000
    evaluation_dir: str = "reports/evaluation"
    optuna_dir: str = "experiments/optuna"


class BusinessRulesConfig(BaseModel):
    fast_track_threshold: float = 0.35
    soc_reject_threshold: float = 0.72
    high_ticket_2fa_amount: float = 200.0
    top_shap_reasons: int = 5


class GovernanceConfig(BaseModel):
    min_auc_roc: float = 0.85
    registry_path: str = "models/registry/registry.json"
    models_dir: str = "models"
    upload_champion_to_minio: bool = False


class MonitoringConfig(BaseModel):
    psi_threshold: float = 0.25
    ks_pvalue_threshold: float = 0.01
    min_auc_roc: float = 0.85
    max_fraud_rate: float = 0.05
    psi_bins: int = 10
    key_features: list[str] = Field(
        default_factory=lambda: [
            "log_TransactionAmt",
            "TransactionAmt",
            "hora_sin",
            "hora_cos",
            "C1",
            "D1",
        ]
    )
    report_dir: str = "reports/monitoring"
    upload_audit_to_minio: bool = False


class InferenceConfig(BaseModel):
    predictions_dir: str = "reports/predictions"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_dir: str = "logs"
    log_file: str = "izipay_mlops.log"
    max_bytes: int = 10 * 1024 * 1024
    backup_count: int = 5


class ProjectMetaConfig(BaseModel):
    name: str = "izipay-mlops"
    version: str = "1.0.0"
    random_state: int = 42
    dag_id: str = "izipay_mlops_xgboost"


class AppConfig(BaseModel):
    project: ProjectMetaConfig = Field(default_factory=ProjectMetaConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    schema_cfg: SchemaConfig = Field(default_factory=SchemaConfig, alias="schema")
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    eda: EDAConfig = Field(default_factory=EDAConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    business_rules: BusinessRulesConfig = Field(default_factory=BusinessRulesConfig)
    governance: GovernanceConfig = Field(default_factory=GovernanceConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = {"populate_by_name": True}


class EnvSettings(BaseSettings):
    """Variables de entorno y secretos cargados desde `.env` o el sistema operativo."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_source: str | None = Field(default=None, alias="DATA_SOURCE")
    minio_endpoint: str = Field(default="http://minio:9000", alias="MINIO_ENDPOINT")
    minio_access_key: str = Field(default="", alias="MINIO_ACCESS_KEY")
    minio_secret_key: str = Field(default="", alias="MINIO_SECRET_KEY")
    minio_bucket: str | None = Field(default=None, alias="MINIO_BUCKET")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")
    minio_region: str = Field(default="us-east-1", alias="MINIO_REGION")

    n8n_webhook_url: str = Field(
        default="http://n8n:5678/webhook/airflow-izipay",
        alias="N8N_WEBHOOK_URL",
    )
    n8n_soc_alert_webhook_url: str = Field(
        default="",
        alias="N8N_SOC_ALERT_WEBHOOK_URL",
    )
    n8n_feedback_webhook_url: str = Field(
        default="",
        alias="N8N_FEEDBACK_WEBHOOK_URL",
    )
    soc_alert_bands: str = Field(
        default="RECHAZO_PREVENTIVO_SOC",
        alias="SOC_ALERT_BANDS",
    )
    n8n_webhook_timeout_seconds: int = Field(default=15, alias="N8N_WEBHOOK_TIMEOUT_SECONDS")

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8010, alias="API_PORT")
    api_key: str = Field(default="", alias="API_KEY")
    model_load_from_minio: bool = Field(default=False, alias="MODEL_LOAD_FROM_MINIO")

    # RAG con LangChain + Qdrant + Ollama Embeddings + Gemini/Ollama LLM
    qdrant_url: str = Field(default="http://qdrant:6333", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    qdrant_rag_collection: str = Field(
        default="izipay_conocimiento_rag",
        alias="QDRANT_RAG_COLLECTION",
    )
    ollama_base_url: str = Field(default="http://ollama:11434", alias="OLLAMA_BASE_URL")
    ollama_embedding_model: str = Field(
        default="nomic-embed-text",
        alias="OLLAMA_EMBEDDING_MODEL",
    )
    rag_llm_provider: str = Field(default="gemini", alias="RAG_LLM_PROVIDER")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    ollama_chat_model: str = Field(default="qwen3:4b", alias="OLLAMA_CHAT_MODEL")

    log_level: str | None = Field(default=None, alias="LOG_LEVEL")


class SettingsBundle(BaseModel):
    """Contenedor unificado de configuración de negocio, hiperparámetros y entorno."""

    root_dir: Path
    config: AppConfig
    hyperparameters: dict[str, Any]
    env: EnvSettings

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        path = Path(relative_or_abs)
        if path.is_absolute():
            return path
        return self.root_dir / path


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Archivo de configuración no encontrado: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            raise ConfigurationError(f"El archivo YAML no contiene un diccionario válido: {path}")
        return data
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Error de sintaxis YAML en {path}: {exc}") from exc


def load_settings(
    root_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    hyperparameters_path: Path | str | None = None,
    env_file: Path | str | None = None,
) -> SettingsBundle:
    """Carga y valida `config.yaml`, `hyperparameters.yaml` y `.env`."""
    base_dir = Path(root_dir).resolve() if root_dir is not None else Path.cwd().resolve()
    cfg_path = Path(config_path) if config_path is not None else base_dir / "config" / "config.yaml"
    hp_path = (
        Path(hyperparameters_path)
        if hyperparameters_path is not None
        else base_dir / "config" / "hyperparameters.yaml"
    )

    raw_cfg = _load_yaml(cfg_path)
    raw_hp = _load_yaml(hp_path)

    config = AppConfig.model_validate(raw_cfg)
    env = EnvSettings(_env_file=env_file) if env_file is not None else EnvSettings()

    # Sobreescrituras explícitas desde entorno
    if env.data_source in ("local", "minio"):
        config.data.source = env.data_source  # type: ignore[assignment]
    if env.minio_bucket:
        config.data.minio.bucket = env.minio_bucket
    if env.log_level:
        config.logging.level = env.log_level

    return SettingsBundle(
        root_dir=base_dir,
        config=config,
        hyperparameters=raw_hp,
        env=env,
    )
