"""Esquemas Pydantic de entrada/salida para la API FastAPI de scoring Izipay."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TransactionInput(BaseModel):
    """Transacción individual para scoring (acepta campos Silver adicionales sin PAN/PII)."""

    model_config = ConfigDict(extra="allow")

    TransactionID: int | None = Field(default=None, description="ID único de la transacción")
    TransactionDT: float | None = Field(default=None, description="Timestamp relativo en segundos")
    TransactionAmt: float = Field(..., ge=0.0, description="Monto de la transacción en USD")
    log_TransactionAmt: float | None = None
    amt_scaled: float | None = None
    hora_sin: float | None = Field(default=0.0, ge=-1.0, le=1.0)
    hora_cos: float | None = Field(default=1.0, ge=-1.0, le=1.0)
    ProductCD: str | None = Field(default="W")
    card1: float | None = None
    card2: float | None = None
    card4: str | None = Field(default="visa")
    card6: str | None = Field(default="debit")
    addr1: float | None = None
    C1: float | None = 1.0
    C2: float | None = 1.0
    C4: float | None = 0.0
    C5: float | None = 0.0
    C6: float | None = 1.0
    C7: float | None = 0.0
    C8: float | None = 0.0
    C9: float | None = 1.0
    C10: float | None = 0.0
    C11: float | None = 1.0
    C12: float | None = 0.0
    C13: float | None = 1.0
    C14: float | None = 1.0
    D1: float | None = 0.0
    D2: float | None = None
    D3: float | None = 0.0
    D4: float | None = 0.0
    D10: float | None = 0.0
    D15: float | None = 0.0


class ShapReason(BaseModel):
    feature: str
    feature_value: float
    shap_value: float
    direction: str


class PredictionOutput(BaseModel):
    transaction_id: int | None
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision_band: str
    requires_2fa_otp: bool
    high_ticket_2fa_rule: bool
    model_version: str
    top_shap_reasons: list[ShapReason] = Field(default_factory=list)


class BatchPredictRequest(BaseModel):
    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=500)
    include_shap: bool = True


class PredictResponse(BaseModel):
    count: int
    predictions: list[PredictionOutput]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ModelInfoResponse(BaseModel):
    version: str
    algorithm: str
    trained_at_utc: str
    feature_count: int
    thresholds: dict[str, float]
    metrics: dict[str, Any]


class ReloadResponse(BaseModel):
    status: str
    model_version: str
    source: str


class FeedbackInput(BaseModel):
    """Decisión humana del analista SOC (Human-in-the-Loop) sobre una transacción evaluada."""

    transaction_id: int | None = Field(default=None, description="ID de la transacción revisada")
    fraud_probability: float = Field(..., ge=0.0, le=1.0, description="Probabilidad estimada por el modelo")
    decision_band: str = Field(..., description="Banda operativa asignada por el modelo")
    model_version: str = Field(..., description="Versión del modelo que generó la predicción")
    human_label: Literal["FRAUDE_CONFIRMADO", "FALSO_POSITIVO"] = Field(
        ..., description="Resolución humana del analista SOC"
    )
    analyst_name: str = Field(default="Analista SOC", max_length=100)
    comment: str = Field(default="", max_length=500)


class FeedbackResponse(BaseModel):
    status: str
    timestamp_utc: str
    transaction_id: int | None
    human_label: str
    stored_locally: bool
    forwarded_to_n8n: bool


class RagQueryRequest(BaseModel):
    """Consulta en lenguaje natural contra la base vectorial Qdrant mediante LangChain."""

    question: str = Field(..., min_length=3, max_length=1500, description="Pregunta para el Copiloto RAG")
    top_k: int = Field(default=4, ge=1, le=12, description="Número de fragmentos semánticos a recuperar")
    filter_archivo: str | None = Field(
        default=None,
        description="Filtro opcional por metadata.archivo (ej. reporte_diario_airflow.txt)",
    )


class RagSourceItem(BaseModel):
    archivo: str
    score: float
    snippet: str


class RagQueryResponse(BaseModel):
    question: str
    answer: str
    llm_provider: str
    llm_model: str
    embedding_model: str
    collection: str
    latency_ms: float
    sources: list[RagSourceItem] = Field(default_factory=list)
    ai_transparency_notice: str
