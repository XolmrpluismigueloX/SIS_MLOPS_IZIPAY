"""Aplicación FastAPI para scoring en tiempo real (`/health`, `/model/info`, `/predict`, `/model/reload`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, status

from izipay_mlops.api.schemas import (
    BatchPredictRequest,
    HealthResponse,
    ModelInfoResponse,
    PredictResponse,
    ReloadResponse,
    TransactionInput,
)
from izipay_mlops.data.minio_client import MinioStorage
from izipay_mlops.inference.predictor import FraudPredictor
from izipay_mlops.logging_config import get_logger, setup_logging
from izipay_mlops.monitoring.webhook_notifier import build_soc_alert_payload, send_soc_alert_safe
from izipay_mlops.persistence.joblib_manager import ModelArtifactBundle, load_model_bundle
from izipay_mlops.persistence.minio_model_store import MinioModelStore
from izipay_mlops.persistence.model_registry import ModelRegistry
from izipay_mlops.settings import SettingsBundle, load_settings

logger = get_logger("api.main")


class ModelState:
    """Estado en memoria del predictor cargado para la API."""

    def __init__(self, settings: SettingsBundle) -> None:
        self.settings = settings
        self.bundle: ModelArtifactBundle | None = None
        self.predictor: FraudPredictor | None = None
        self.source: str = "unloaded"

    def load(self, from_minio: bool | None = None) -> tuple[ModelArtifactBundle, str]:
        use_minio = self.settings.env.model_load_from_minio if from_minio is None else from_minio
        gov_cfg = self.settings.config.governance
        models_dir = self.settings.resolve_path(gov_cfg.models_dir)

        version_dir: Path | None = None
        source = "local_registry"

        if use_minio:
            storage = MinioStorage.from_env(
                env=self.settings.env,
                bucket=self.settings.config.data.minio.bucket,
            )
            store = MinioModelStore(
                storage=storage,
                models_prefix=self.settings.config.data.minio.models_prefix,
            )
            dest = models_dir / "champion_minio"
            version_dir = store.download_champion(dest)
            source = "minio_champion"
        else:
            registry = ModelRegistry(
                registry_path=self.settings.resolve_path(gov_cfg.registry_path),
                min_auc_roc=gov_cfg.min_auc_roc,
            )
            champ = registry.get_champion() or registry.get_latest_model()
            if champ is not None:
                cand = Path(champ["version_dir"])
                if not cand.is_absolute():
                    cand = self.settings.resolve_path(cand)
                version_dir = cand
                source = f"local_{champ.get('status', 'registry')}"
            else:
                latest_ptr = models_dir / "latest_version.txt"
                if latest_ptr.exists():
                    ver = latest_ptr.read_text(encoding="utf-8").strip()
                    version_dir = models_dir / ver
                    source = "local_latest"

        if version_dir is None or not version_dir.exists():
            raise FileNotFoundError(
                "No se encontró un modelo champion local ni en MinIO. Ejecute `python main.py pipeline`."
            )

        bundle = load_model_bundle(version_dir)
        self.bundle = bundle
        self.predictor = FraudPredictor(
            bundle=bundle,
            top_shap_reasons=self.settings.config.business_rules.top_shap_reasons,
        )
        self.source = source
        logger.info("Modelo cargado en API: version=%s, source=%s", bundle.version, source)
        return bundle, source


def create_app(settings: SettingsBundle | None = None) -> FastAPI:
    """Factory de aplicación FastAPI con inyección de configuración."""
    cfg = settings or load_settings()
    setup_logging(
        level=cfg.config.logging.level,
        log_dir=cfg.resolve_path(cfg.config.logging.log_dir),
        log_file=cfg.config.logging.log_file,
    )

    state = ModelState(cfg)
    try:
        state.load()
    except Exception as exc:
        logger.warning("API iniciada sin modelo cargado aún: %s", exc)

    fastapi_app = FastAPI(
        title="Izipay MLOps Fraud Detection API",
        version=cfg.config.project.version,
        description="Servicio de scoring de fraude en tiempo real (XGBoost + SHAP + bandas Izipay).",
    )
    fastapi_app.state.model_state = state

    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = cfg.env.api_key.strip()
        if expected and x_api_key != expected:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="API Key inválida o ausente en header X-API-Key.",
            )

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=state.predictor is not None,
            model_version=state.bundle.version if state.bundle else None,
        )

    @fastapi_app.get("/model/info", response_model=ModelInfoResponse, dependencies=[Depends(verify_api_key)])
    def model_info() -> ModelInfoResponse:
        if state.bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No hay modelo champion cargado actualmente.",
            )
        b = state.bundle
        return ModelInfoResponse(
            version=b.version,
            algorithm=b.algorithm,
            trained_at_utc=b.trained_at_utc,
            feature_count=len(b.feature_names),
            thresholds=b.thresholds,
            metrics=b.metrics,
        )

    @fastapi_app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
    def predict(
        payload: TransactionInput | BatchPredictRequest,
        background_tasks: BackgroundTasks,
    ) -> PredictResponse:
        if state.predictor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="El modelo no está cargado. Ejecute entrenamiento o llame a POST /model/reload.",
            )

        if isinstance(payload, BatchPredictRequest):
            records = [tx.model_dump() for tx in payload.transactions]
            include_shap = payload.include_shap
        else:
            records = [payload.model_dump()]
            include_shap = True

        # Nota de gobernanza (Ley 29733 / PCI): nunca loguear payload crudo ni posibles campos PII/PAN
        logger.info("Solicitud /predict recibida para %d transacción(es)", len(records))
        df = pd.DataFrame(records)
        results: list[dict[str, Any]] = state.predictor.predict_dataframe(df, include_shap=include_shap)

        # Enviar alerta en segundo plano a n8n -> Telegram si corresponde la banda operativa
        soc_webhook = cfg.env.n8n_soc_alert_webhook_url.strip()
        if soc_webhook:
            alert_bands = {b.strip() for b in cfg.env.soc_alert_bands.split(",") if b.strip()}
            for rec, pred in zip(records, results, strict=False):
                if pred.get("decision_band") in alert_bands:
                    alert_payload = build_soc_alert_payload(prediction=pred, transaction_record=rec)
                    background_tasks.add_task(
                        send_soc_alert_safe,
                        soc_webhook,
                        alert_payload,
                        cfg.env.n8n_webhook_timeout_seconds,
                    )

        return PredictResponse(count=len(results), predictions=results)

    @fastapi_app.post("/model/reload", response_model=ReloadResponse, dependencies=[Depends(verify_api_key)])
    def reload_model(from_minio: bool | None = None) -> ReloadResponse:
        try:
            bundle, source = state.load(from_minio=from_minio)
            return ReloadResponse(status="reloaded", model_version=bundle.version, source=source)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"No se pudo recargar el modelo champion: {exc}",
            ) from exc

    return fastapi_app


app = create_app()
