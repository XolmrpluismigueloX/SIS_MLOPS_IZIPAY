"""Adaptador HTTP para enviar alertas y auditorías al Webhook WF-1B de n8n."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx

from izipay_mlops.exceptions import MonitoringError
from izipay_mlops.logging_config import get_logger

logger = get_logger("monitoring.webhook_notifier")


def build_n8n_wf1b_payload(
    run_id: str,
    psi: float,
    auc_roc: float,
    tasa_fraude: float,
    alerta_critica: bool,
    dag_id: str = "izipay_mlops_xgboost",
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Construye el contrato JSON exacto que espera el flujo WF-1B de n8n."""
    return {
        "timestamp_utc": timestamp_utc or datetime.now(UTC).isoformat(),
        "dag_id": dag_id,
        "run_id": run_id,
        "psi": round(float(psi), 6),
        "auc_roc": round(float(auc_roc), 6),
        "tasa_fraude": round(float(tasa_fraude), 6),
        "alerta_critica": bool(alerta_critica),
    }


class N8nWebhookNotifier:
    """Adaptador HTTPX para notificar eventos de monitoreo a n8n WF-1B."""

    def __init__(self, webhook_url: str, timeout_seconds: int = 15) -> None:
        self.webhook_url = webhook_url
        self.timeout_seconds = int(timeout_seconds)

    def notify(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Envía POST JSON al webhook productivo de n8n."""
        try:
            logger.info("Enviando alerta de monitoreo a n8n WF-1B: %s", self.webhook_url)
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(self.webhook_url, json=payload)
                response.raise_for_status()
            logger.info("Webhook n8n respondió HTTP %d", response.status_code)
            return {
                "status_code": response.status_code,
                "url": self.webhook_url,
                "response_text": response.text[:500],
            }
        except httpx.HTTPError as exc:
            raise MonitoringError(f"Fallo al notificar webhook n8n ({self.webhook_url}): {exc}") from exc
