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
            logger.info("Enviando alerta a webhook n8n: %s", self.webhook_url)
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


def build_soc_alert_payload(
    prediction: dict[str, Any],
    transaction_record: dict[str, Any],
) -> dict[str, Any]:
    """Construye el payload JSON de alerta SOC en tiempo real para n8n -> Telegram."""
    tx_id = prediction.get("transaction_id")
    prob = float(prediction.get("fraud_probability", 0.0))
    prob_pct = round(prob * 100.0, 2)
    band = str(prediction.get("decision_band", "RECHAZO_PREVENTIVO_SOC"))
    model_version = str(prediction.get("model_version", "unknown"))
    amt = transaction_record.get("TransactionAmt")
    product_cd = transaction_record.get("ProductCD")
    card4 = transaction_record.get("card4")
    card6 = transaction_record.get("card6")
    reasons = list(prediction.get("top_shap_reasons", []))

    reasons_lines = []
    for idx, r in enumerate(reasons[:5], start=1):
        arrow = "▲" if r.get("direction") == "increases_fraud_risk" else "▼"
        reasons_lines.append(
            f"{idx}. {r.get('feature')} = {r.get('feature_value')} ({arrow} SHAP {r.get('shap_value'):+.4f})"
        )
    reasons_text = "\n".join(reasons_lines) if reasons_lines else "Sin motivos SHAP disponibles"

    amt_str = f"${float(amt):,.2f}" if amt is not None else "N/A"
    telegram_message = (
        "🚨 ALERTA FRAUDE SOC — IZIPAY\n"
        f"• Transacción ID: {tx_id}\n"
        f"• Probabilidad de fraude: {prob_pct:.2f}%\n"
        f"• Banda operativa: {band}\n"
        f"• Monto: {amt_str} | Producto: {product_cd} | Tarjeta: {card4}/{card6}\n"
        f"• Modelo: {model_version}\n\n"
        "🧠 Top motivos SHAP:\n"
        f"{reasons_text}"
    )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "event_type": "SOC_FRAUD_ALERT",
        "transaction_id": tx_id,
        "transaction_amt": float(amt) if amt is not None else None,
        "product_cd": product_cd,
        "card4": card4,
        "card6": card6,
        "fraud_probability": round(prob, 6),
        "fraud_probability_pct": prob_pct,
        "decision_band": band,
        "requires_2fa_otp": bool(prediction.get("requires_2fa_otp", False)),
        "model_version": model_version,
        "top_shap_reasons": reasons,
        "telegram_message": telegram_message,
    }


def send_soc_alert_safe(webhook_url: str, payload: dict[str, Any], timeout_seconds: int = 10) -> None:
    """Envía alerta SOC a n8n en segundo plano sin propagar errores hacia FastAPI."""
    try:
        notifier = N8nWebhookNotifier(webhook_url=webhook_url, timeout_seconds=timeout_seconds)
        notifier.notify(payload)
    except Exception as exc:
        logger.warning("No se pudo enviar alerta SOC a n8n (%s): %s", webhook_url, exc)
