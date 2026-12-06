"""Pruebas de monitoreo (PSI/KS/alerta n8n WF-1B) y flujo E2E completo con FastAPI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from izipay_mlops.api.main import create_app
from izipay_mlops.monitoring.data_drift import compute_psi
from izipay_mlops.monitoring.webhook_notifier import build_n8n_wf1b_payload, build_soc_alert_payload
from izipay_mlops.pipelines.training_pipeline import run_training_pipeline
from izipay_mlops.settings import SettingsBundle


def test_psi_detects_distribution_shift() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(loc=4.0, scale=0.8, size=2000)
    same = rng.normal(loc=4.0, scale=0.8, size=2000)
    shifted = rng.normal(loc=6.5, scale=0.8, size=2000)

    psi_same = compute_psi(ref, same)
    psi_shifted = compute_psi(ref, shifted)

    assert psi_same < 0.10
    assert psi_shifted > 0.25


def test_n8n_wf1b_payload_contract() -> None:
    payload = build_n8n_wf1b_payload(
        run_id="run_test_01",
        psi=0.31,
        auc_roc=0.88,
        tasa_fraude=0.036,
        alerta_critica=True,
    )
    expected_keys = {
        "timestamp_utc",
        "dag_id",
        "run_id",
        "psi",
        "auc_roc",
        "tasa_fraude",
        "alerta_critica",
    }
    assert set(payload.keys()) == expected_keys
    assert payload["dag_id"] == "izipay_mlops_xgboost"
    assert payload["alerta_critica"] is True


def test_soc_alert_payload_contains_telegram_message() -> None:
    pred = {
        "transaction_id": 990001,
        "fraud_probability": 0.880335,
        "decision_band": "RECHAZO_PREVENTIVO_SOC",
        "requires_2fa_otp": False,
        "model_version": "v20261129_055145",
        "top_shap_reasons": [
            {
                "feature": "C1",
                "feature_value": 6,
                "shap_value": 1.59161,
                "direction": "increases_fraud_risk",
            }
        ],
    }
    tx = {"TransactionAmt": 450.0, "ProductCD": "C", "card4": "visa", "card6": "credit"}
    alert = build_soc_alert_payload(prediction=pred, transaction_record=tx)
    assert alert["event_type"] == "SOC_FRAUD_ALERT"
    assert alert["fraud_probability_pct"] == 88.03
    assert "ALERTA FRAUDE SOC" in alert["telegram_message"]
    assert "990001" in alert["telegram_message"]
    assert "C1" in alert["telegram_message"]


def test_end_to_end_pipeline_and_fastapi(
    tmp_settings: SettingsBundle,
    synthetic_parquet: Path,
) -> None:
    # 1. Ejecutar pipeline completo (ingest -> validate -> eda -> preprocess -> features -> train -> evaluate -> register -> monitor)
    ctx = run_training_pipeline(
        settings=tmp_settings,
        with_eda=True,
        with_optimize=False,
        with_monitor=True,
        notify_n8n=False,
    )

    version_dir = Path(ctx.get("version_dir"))
    assert (version_dir / "xgb_model.ubj").exists()
    assert (version_dir / "model_bundle.joblib").exists()
    assert (version_dir / "metadata.json").exists()

    eval_dir = tmp_settings.resolve_path(tmp_settings.config.training.evaluation_dir)
    assert (eval_dir / "evaluation_report.json").exists()
    assert (eval_dir / "roc_curve.png").exists()
    assert (eval_dir / "pr_curve.png").exists()
    assert (eval_dir / "confusion_matrix.png").exists()
    assert (eval_dir / "shap_summary.png").exists()

    eval_report = ctx.get("evaluation_report")
    assert eval_report["metrics"]["auc_roc"] >= 0.85
    assert "subgroup_fairness" in eval_report
    assert {"ProductCD", "card4", "card6", "amount_bucket"}.issubset(
        eval_report["subgroup_fairness"].keys()
    )
    assert ctx.get("registry_entry")["status"] == "champion"

    mon_payload = ctx.get("monitoring_report")["n8n_payload"]
    assert set(mon_payload.keys()) == {
        "timestamp_utc",
        "dag_id",
        "run_id",
        "psi",
        "auc_roc",
        "tasa_fraude",
        "alerta_critica",
    }

    # 2. Probar FastAPI sobre el modelo champion recién generado (con X-API-Key habilitada)
    tmp_settings.env.api_key = "secret-test-key"
    api_app = create_app(settings=tmp_settings)
    client = TestClient(api_app)

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["model_loaded"] is True

    # Sin X-API-Key debe rechazar con 401
    resp_unauth = client.get("/model/info")
    assert resp_unauth.status_code == 401

    headers = {"X-API-Key": "secret-test-key"}
    resp_info = client.get("/model/info", headers=headers)
    assert resp_info.status_code == 200
    assert resp_info.json()["version"] == ctx.get("model_version")

    # Predicción unitaria
    tx_payload = {
        "TransactionID": 999001,
        "TransactionDT": 1234567,
        "TransactionAmt": 450.0,
        "hora_sin": 0.25,
        "hora_cos": 0.96,
        "ProductCD": "C",
        "card1": 5432,
        "card4": "visa",
        "card6": "credit",
        "C1": 8.0,
        "C2": 6.0,
        "D1": 1.0,
    }
    resp_pred = client.post("/predict", json=tx_payload, headers=headers)
    assert resp_pred.status_code == 200
    body = resp_pred.json()
    assert body["count"] == 1
    pred = body["predictions"][0]
    assert 0.0 <= pred["fraud_probability"] <= 1.0
    assert pred["decision_band"] in {"FAST_TRACK", "MITIGACION_2FA_OTP", "RECHAZO_PREVENTIVO_SOC"}
    assert len(pred["top_shap_reasons"]) == 5

    # Recarga de modelo
    resp_reload = client.post("/model/reload", headers=headers)
    assert resp_reload.status_code == 200
    assert resp_reload.json()["status"] == "reloaded"

    # Feedback humano SOC (Human-in-the-Loop)
    fb_payload = {
        "transaction_id": 999001,
        "fraud_probability": pred["fraud_probability"],
        "decision_band": pred["decision_band"],
        "model_version": pred["model_version"],
        "human_label": "FRAUDE_CONFIRMADO",
        "analyst_name": "Analista SOC Test",
        "comment": "Validado en prueba E2E",
    }
    resp_fb = client.post("/feedback", json=fb_payload, headers=headers)
    assert resp_fb.status_code == 200
    assert resp_fb.json()["status"] == "recorded"
    assert resp_fb.json()["stored_locally"] is True

    resp_hist = client.get("/feedback/recent", headers=headers)
    assert resp_hist.status_code == 200
    assert resp_hist.json()["count"] == 1
    assert resp_hist.json()["items"][0]["human_label"] == "FRAUDE_CONFIRMADO"
