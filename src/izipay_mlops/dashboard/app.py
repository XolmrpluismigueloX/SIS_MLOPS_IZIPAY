"""Dashboard interactivo MLOps & SOC para detección de fraude en Izipay (Streamlit + Plotly)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Configuración de página
st.set_page_config(
    page_title="Izipay MLOps · Fraude XGBoost & SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(os.getenv("IZIPAY_ROOT_DIR", Path.cwd())).resolve()
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"
DEFAULT_API_URL = os.getenv("DASHBOARD_API_URL", "http://izipay-mlops-api:8010")
DEFAULT_API_KEY = os.getenv("API_KEY", "")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _band_color(band: str) -> str:
    return {
        "FAST_TRACK": "#2a9d8f",
        "MITIGACION_2FA_OTP": "#e9c46a",
        "RECHAZO_PREVENTIVO_SOC": "#e76f51",
    }.get(band, "#264653")


# ------------------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------------------
st.sidebar.title("🛡️ Izipay MLOps")
st.sidebar.caption("Detección de Fraude · XGBoost + SHAP")

api_url = st.sidebar.text_input("URL API FastAPI", value=DEFAULT_API_URL)
api_key = st.sidebar.text_input("X-API-Key (opcional)", value=DEFAULT_API_KEY, type="password")

if st.sidebar.button("🔄 Recargar artefactos"):
    st.rerun()

eval_report = _load_json(REPORTS_DIR / "evaluation" / "evaluation_report.json")
eda_summary = _load_json(REPORTS_DIR / "eda" / "eda_summary.json")
val_report = _load_json(REPORTS_DIR / "validation" / "validation_report.json")
mon_report = _load_json(REPORTS_DIR / "monitoring" / "latest_monitoring.json")
registry = _load_json(MODELS_DIR / "registry" / "registry.json")

st.title("🛡️ Dashboard MLOps & SOC — Detección de Fraude Izipay")
st.caption(
    "Monitoreo integral de desempeño (XGBoost Classifier), bandas de decisión (0.35 / 0.72), "
    "explicabilidad SHAP, patrones EDA Silver, drift PSI/KS y simulador SOC en tiempo real."
)

if eval_report is None:
    st.warning(
        "Aún no se encuentra `reports/evaluation/evaluation_report.json`. "
        "Ejecute `python main.py pipeline --eda` (o `docker compose run --rm trainer pipeline --eda`) "
        "para generar los artefactos."
    )
    st.stop()

# ------------------------------------------------------------------------------
# KPIs Superiores (Resumen de Gobernanza)
# ------------------------------------------------------------------------------
metrics = eval_report.get("metrics", {})
n8n_payload = (mon_report or {}).get("n8n_payload", {})
champ = (registry or {}).get("champion") or {}

auc_val = float(metrics.get("auc_roc", 0.0))
pr_auc_val = float(metrics.get("pr_auc", 0.0))
recall_val = float(metrics.get("recall", 0.0))
fpr_val = float(metrics.get("fpr_inclusion_error", 0.0))
psi_val = float(n8n_payload.get("psi", 0.0))
alerta_critica = bool(n8n_payload.get("alerta_critica", False))

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Versión Champion", str(champ.get("version", eval_report.get("model_version", "N/A"))))
k2.metric(
    "AUC-ROC (Test)",
    f"{auc_val:.4f}",
    delta=f"{auc_val - 0.85:+.4f} vs 0.85",
)
k3.metric("PR-AUC (Test)", f"{pr_auc_val:.4f}")
k4.metric("Recall Fraude (@0.50)", f"{recall_val:.2%}")
k5.metric("Error Inclusión FPR", f"{fpr_val:.2%}")
k6.metric(
    "Drift PSI / Alerta",
    f"{psi_val:.4f}",
    delta="CRÍTICA" if alerta_critica else "Estable (<0.25)",
    delta_color="inverse" if alerta_critica else "normal",
)

# ------------------------------------------------------------------------------
# Pestañas principales
# ------------------------------------------------------------------------------
tab_exec, tab_bands, tab_shap, tab_eda, tab_drift, tab_soc = st.tabs(
    [
        "📊 Resumen & Baselines",
        "🚦 Bandas Izipay & Evaluación",
        "🧠 Explicabilidad SHAP",
        "🔍 EDA Capa Silver",
        "📉 Drift PSI/KS & n8n",
        "⚡ Simulador SOC (/predict)",
    ]
)

# ==============================================================================
# TAB 1: Resumen Ejecutivo, Baselines y Champion/Challenger
# ==============================================================================
with tab_exec:
    st.subheader("Comparativa XGBoost Champion vs. Baselines de Referencia")
    baselines = eval_report.get("baselines", {})
    dummy_m = baselines.get("dummy_stratified", {})
    lr_m = baselines.get("logistic_regression_balanced", {})

    comp_df = pd.DataFrame(
        [
            {
                "Modelo": "XGBoost Classifier (Champion)",
                "AUC-ROC": metrics.get("auc_roc", 0.0),
                "PR-AUC": metrics.get("pr_auc", 0.0),
                "Recall": metrics.get("recall", 0.0),
                "Precision": metrics.get("precision", 0.0),
                "F1-Score": metrics.get("f1_score", 0.0),
                "Brier Score": metrics.get("brier_score", 0.0),
            },
            {
                "Modelo": "Logistic Regression (Balanceada)",
                "AUC-ROC": lr_m.get("auc_roc", 0.0),
                "PR-AUC": lr_m.get("pr_auc", 0.0),
                "Recall": lr_m.get("recall", 0.0),
                "Precision": lr_m.get("precision", 0.0),
                "F1-Score": lr_m.get("f1_score", 0.0),
                "Brier Score": lr_m.get("brier_score", 0.0),
            },
            {
                "Modelo": "Dummy Stratified",
                "AUC-ROC": dummy_m.get("auc_roc", 0.0),
                "PR-AUC": dummy_m.get("pr_auc", 0.0),
                "Recall": dummy_m.get("recall", 0.0),
                "Precision": dummy_m.get("precision", 0.0),
                "F1-Score": dummy_m.get("f1_score", 0.0),
                "Brier Score": dummy_m.get("brier_score", 0.0),
            },
        ]
    )

    melted = comp_df.melt(
        id_vars="Modelo",
        value_vars=["AUC-ROC", "PR-AUC", "Recall", "Precision", "F1-Score"],
        var_name="Métrica",
        value_name="Valor",
    )
    fig_comp = px.bar(
        melted,
        x="Métrica",
        y="Valor",
        color="Modelo",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=["#2a9d8f", "#457b9d", "#adb5bd"],
        title="Desempeño en Test Holdout Temporal: XGBoost vs. Baselines",
    )
    fig_comp.add_hline(y=0.85, line_dash="dot", line_color="#e76f51", annotation_text="Umbral Gobernanza AUC 0.85")
    fig_comp.update_layout(yaxis_range=[0, 1.05], height=420)
    st.plotly_chart(fig_comp, use_container_width=True)

    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Historial Champion / Challenger (`models/registry/registry.json`)")
    if registry and registry.get("models"):
        reg_rows = [
            {
                "Versión": m.get("version"),
                "Estado": m.get("status"),
                "Algoritmo": m.get("algorithm"),
                "AUC-ROC": m.get("auc_roc"),
                "PR-AUC": m.get("pr_auc"),
                "Registrado UTC": m.get("registered_at_utc"),
                "Motivo Gobernanza": m.get("promotion_reason"),
            }
            for m in reversed(registry["models"])
        ]
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No hay historial de modelos en el registry aún.")

# ==============================================================================
# TAB 2: Bandas Operativas Izipay & Curvas de Evaluación
# ==============================================================================
with tab_bands:
    st.subheader("Política de 3 Bandas Operativas Izipay (0.35 / 0.72)")
    bands = eval_report.get("operational_bands", {})
    if bands:
        band_order = ["FAST_TRACK", "MITIGACION_2FA_OTP", "RECHAZO_PREVENTIVO_SOC"]
        band_rows = []
        for b in band_order:
            info = bands.get(b, {})
            band_rows.append(
                {
                    "Banda": b,
                    "Transacciones": info.get("count", 0),
                    "% Volumen": round(info.get("share_of_volume", 0.0) * 100, 2),
                    "Fraudes Reales": info.get("fraud_count", 0),
                    "% Captura Fraude": round(info.get("fraud_capture_share", 0.0) * 100, 2),
                    "Tasa Fraude Interna (%)": round(info.get("fraud_rate_in_band", 0.0) * 100, 2),
                }
            )
        bands_df = pd.DataFrame(band_rows)

        c1, c2 = st.columns(2)
        with c1:
            fig_vol = px.bar(
                bands_df,
                x="Banda",
                y=["% Volumen", "% Captura Fraude"],
                barmode="group",
                text_auto=".1f",
                color_discrete_sequence=["#457b9d", "#e76f51"],
                title="Distribución de Volumen vs. Captura de Fraude por Banda (%)",
            )
            fig_vol.update_layout(height=380)
            st.plotly_chart(fig_vol, use_container_width=True)

        with c2:
            fig_rate = px.bar(
                bands_df,
                x="Banda",
                y="Tasa Fraude Interna (%)",
                color="Banda",
                text_auto=".2f",
                color_discrete_map={b: _band_color(b) for b in band_order},
                title="Concentración de Fraude Real dentro de cada Banda (%)",
            )
            fig_rate.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_rate, use_container_width=True)

        st.dataframe(bands_df, use_container_width=True, hide_index=True)

    st.subheader("Matriz de Confusión por Umbral Operativo")
    th_choice = st.radio(
        "Seleccionar umbral de evaluación:",
        options=[
            ("Umbral Mitigación 2FA/OTP (≥ 0.35)", "metrics_at_mitigation_threshold"),
            ("Umbral Estándar (≥ 0.50)", "metrics"),
            ("Umbral Bloqueo SOC (≥ 0.72)", "metrics_at_soc_threshold"),
        ],
        format_func=lambda x: x[0],
        horizontal=True,
        index=2,
    )
    selected_m = eval_report.get(th_choice[1], metrics)
    cm_dict = selected_m.get("confusion_matrix", {})
    cm_z = [
        [cm_dict.get("tn", 0), cm_dict.get("fp", 0)],
        [cm_dict.get("fn", 0), cm_dict.get("tp", 0)],
    ]
    fig_cm = px.imshow(
        cm_z,
        text_auto=",",
        x=["Predicción: Legítima (0)", "Predicción: Alerta/Bloqueo (1)"],
        y=["Real: Legítima (0)", "Real: Fraude (1)"],
        color_continuous_scale="Blues",
        title=f"Matriz de Confusión — {th_choice[0]} (Recall={selected_m.get('recall', 0):.2%}, FPR={selected_m.get('fpr_inclusion_error', 0):.2%})",
    )
    fig_cm.update_layout(height=360)
    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Curvas ROC y Precision-Recall (Test Holdout)")
    p1, p2 = st.columns(2)
    roc_img = REPORTS_DIR / "evaluation" / "roc_curve.png"
    pr_img = REPORTS_DIR / "evaluation" / "pr_curve.png"
    if roc_img.exists():
        p1.image(str(roc_img), caption="Curva ROC (XGBoost vs. LogReg Balanceada)", use_container_width=True)
    if pr_img.exists():
        p2.image(str(pr_img), caption="Curva Precision-Recall (métrica clave en desbalanceo)", use_container_width=True)

    st.divider()
    st.subheader("⚖️ Auditoría de Sesgo y Equidad por Subgrupos (D.S. N° 115-2025-PCM)")
    fairness = eval_report.get("subgroup_fairness", {})
    if fairness:
        dim_choice = st.selectbox(
            "Seleccionar dimensión operativa para auditar disparidad (Recall vs. Error de Inclusión FPR):",
            options=list(fairness.keys()),
            key="fairness_dim_select",
        )
        dim_data = fairness[dim_choice]
        f_k1, f_k2, f_k3 = st.columns(3)
        f_k1.metric("Brecha Máxima FPR", f"{dim_data.get('max_fpr_gap', 0.0):.2%}")
        f_k2.metric("Brecha Máxima Recall", f"{dim_data.get('max_recall_gap', 0.0):.2%}")
        f_k3.metric(
            "Estado Equidad (FPR Gap <= 15%)",
            "ALERTA" if dim_data.get("fairness_fpr_alert") else "CONFORME",
        )

        g_rows = [
            {
                "Subgrupo": grp,
                "Transacciones": info.get("count", 0),
                "Tasa Fraude (%)": round(info.get("fraud_rate", 0.0) * 100, 2),
                "AUC-ROC": info.get("auc_roc"),
                "Recall (%)": round(info.get("recall", 0.0) * 100, 2),
                "FPR Inclusión (%)": round(info.get("fpr_inclusion_error", 0.0) * 100, 2),
            }
            for grp, info in dim_data.get("groups", {}).items()
        ]
        if g_rows:
            g_df = pd.DataFrame(g_rows)
            fig_fair = px.bar(
                g_df,
                x="Subgrupo",
                y=["Recall (%)", "FPR Inclusión (%)"],
                barmode="group",
                text_auto=".1f",
                color_discrete_sequence=["#2a9d8f", "#e76f51"],
                title=f"Auditoría de Desempeño y Sesgo por `{dim_choice}` (@0.50)",
            )
            fig_fair.update_layout(height=360)
            st.plotly_chart(fig_fair, use_container_width=True)
            st.dataframe(g_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Ejecute `docker compose run --rm trainer evaluate --no-shap` en el VPS para poblar "
            "las métricas de equidad por subgrupos (`ProductCD`, `card4`, `card6`, `amount_bucket`)."
        )

# ==============================================================================
# TAB 3: Explicabilidad SHAP & Importancia de Variables
# ==============================================================================
with tab_shap:
    st.subheader("Importancia Global SHAP (TreeExplainer) y Gain XGBoost")
    shap_imp = eval_report.get("top_shap_importances", {})
    feat_imp = eval_report.get("top_feature_importances", {})

    s1, s2 = st.columns(2)
    with s1:
        if shap_imp:
            shap_df = pd.DataFrame(
                [{"Feature": k, "Mean |SHAP|": v} for k, v in list(shap_imp.items())[:15]]
            ).iloc[::-1]
            fig_shap = px.bar(
                shap_df,
                x="Mean |SHAP|",
                y="Feature",
                orientation="h",
                color="Mean |SHAP|",
                color_continuous_scale="Tealgrn",
                title="Top-15 Variables por Impacto Medio Absoluto |SHAP|",
            )
            fig_shap.update_layout(height=480, coloraxis_showscale=False)
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("No se encontraron importancias SHAP en `evaluation_report.json`.")

    with s2:
        if feat_imp:
            fi_df = pd.DataFrame(
                [{"Feature": k, "Importancia": v} for k, v in list(feat_imp.items())[:15]]
            ).iloc[::-1]
            fig_fi = px.bar(
                fi_df,
                x="Importancia",
                y="Feature",
                orientation="h",
                color="Importancia",
                color_continuous_scale="Blues",
                title="Top-15 Importancia Nativa XGBoost",
            )
            fig_fi.update_layout(height=480, coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

    shap_png = REPORTS_DIR / "evaluation" / "shap_summary.png"
    if shap_png.exists():
        st.subheader("SHAP Beeswarm Summary Plot (Auditoría D.S. N° 115-2025-PCM / OFIS-GML-P07)")
        st.image(str(shap_png), use_container_width=True)

# ==============================================================================
# TAB 4: EDA Capa Silver
# ==============================================================================
with tab_eda:
    st.subheader("Patrones de Fraude en Capa Silver (`transactions_silver.parquet`)")
    if eda_summary is None:
        st.info("Ejecute el pipeline con `--eda` para visualizar los gráficos exploratorios.")
    else:
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Transacciones", f"{eda_summary.get('row_count', 0):,}")
        e2.metric("Casos de Fraude", f"{eda_summary.get('fraud_count', 0):,}")
        e3.metric("Tasa Base de Fraude", f"{eda_summary.get('fraud_rate', 0.0):.2%}")

        c_prod, c_card = st.columns(2)
        prod_map = eda_summary.get("fraud_rate_by_productcd", {})
        if prod_map:
            prod_df = pd.DataFrame(
                [{"ProductCD": k, "Tasa Fraude (%)": round(v * 100, 2)} for k, v in prod_map.items()]
            )
            fig_prod = px.bar(
                prod_df,
                x="ProductCD",
                y="Tasa Fraude (%)",
                text_auto=".2f",
                color="Tasa Fraude (%)",
                color_continuous_scale="Reds",
                title="Tasa de Fraude por Tipo de Producto (ProductCD)",
            )
            fig_prod.update_layout(coloraxis_showscale=False, height=360)
            c_prod.plotly_chart(fig_prod, use_container_width=True)

        card_map = eda_summary.get("fraud_rate_by_card4", {})
        if card_map:
            card_df = pd.DataFrame(
                [{"Franquicia (card4)": k, "Tasa Fraude (%)": round(v * 100, 2)} for k, v in card_map.items()]
            )
            fig_card = px.bar(
                card_df,
                x="Franquicia (card4)",
                y="Tasa Fraude (%)",
                text_auto=".2f",
                color="Tasa Fraude (%)",
                color_continuous_scale="OrRd",
                title="Tasa de Fraude por Franquicia (card4)",
            )
            fig_card.update_layout(coloraxis_showscale=False, height=360)
            c_card.plotly_chart(fig_card, use_container_width=True)

        hour_map = eda_summary.get("fraud_rate_by_hour", {})
        if hour_map:
            hour_df = pd.DataFrame(
                sorted(
                    [{"Hora": int(k), "Tasa Fraude (%)": round(v * 100, 2)} for k, v in hour_map.items()],
                    key=lambda r: r["Hora"],
                )
            )
            fig_hour = px.line(
                hour_df,
                x="Hora",
                y="Tasa Fraude (%)",
                markers=True,
                title="Estacionalidad Horaria: Tasa de Fraude por Hora del Día (0–23h)",
            )
            fig_hour.update_traces(line_color="#e76f51", line_width=2.5)
            fig_hour.update_layout(xaxis={"dtick": 2}, height=360)
            st.plotly_chart(fig_hour, use_container_width=True)

        log_amt_png = REPORTS_DIR / "eda" / "log_amount_by_class.png"
        if log_amt_png.exists():
            st.image(str(log_amt_png), caption="Distribución de log_TransactionAmt por Clase", use_container_width=True)

# ==============================================================================
# TAB 5: Monitoreo de Drift (PSI / KS) & Webhook n8n WF-1B
# ==============================================================================
with tab_drift:
    st.subheader("Monitoreo de Estabilidad (PSI + Test Kolmogorov-Smirnov)")
    if mon_report is None:
        st.info("No existe `reports/monitoring/latest_monitoring.json`. Ejecute `python main.py monitor`.")
    else:
        drift_features = mon_report.get("drift", {}).get("features", {})
        if drift_features:
            drift_rows = [
                {
                    "Feature": feat,
                    "PSI": info.get("psi", 0.0),
                    "Alerta PSI (>0.25)": info.get("psi_alert", False),
                    "KS Statistic": info.get("ks_statistic", 0.0),
                    "KS p-value": info.get("ks_pvalue", 1.0),
                    "KS Drift (<0.01)": info.get("ks_drift_detected", False),
                }
                for feat, info in drift_features.items()
            ]
            drift_df = pd.DataFrame(drift_rows).sort_values(by="PSI", ascending=False)

            fig_psi = px.bar(
                drift_df,
                x="Feature",
                y="PSI",
                color="Alerta PSI (>0.25)",
                text_auto=".4f",
                color_discrete_map={False: "#2a9d8f", True: "#e76f51"},
                title="Population Stability Index (PSI) por Variable Clave",
            )
            fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#e76f51", annotation_text="Umbral Crítico PSI = 0.25")
            fig_psi.add_hline(y=0.10, line_dash="dot", line_color="#e9c46a", annotation_text="Alerta Moderada PSI = 0.10")
            fig_psi.update_layout(height=380)
            st.plotly_chart(fig_psi, use_container_width=True)
            st.dataframe(drift_df, use_container_width=True, hide_index=True)

        st.subheader("Último Payload Contractual para Webhook n8n (`WF-1B`)")
        st.json(mon_report.get("n8n_payload", {}))

# ==============================================================================
# TAB 6: Simulador SOC en Tiempo Real (POST /predict)
# ==============================================================================
with tab_soc:
    st.subheader("Simulador SOC en Tiempo Real contra FastAPI (`POST /predict`)")
    st.caption(f"Endpoint configurado: `{api_url.rstrip('/')}/predict`")

    with st.form("soc_simulator_form"):
        f1, f2, f3, f4 = st.columns(4)
        tx_id = f1.number_input("TransactionID", min_value=1, value=990001, step=1)
        tx_amt = f2.number_input("Monto USD (TransactionAmt)", min_value=1.0, max_value=50000.0, value=450.0, step=10.0)
        hour_of_day = f3.slider("Hora del día (0–23h)", min_value=0, max_value=23, value=3)
        product_cd = f4.selectbox("ProductCD", options=["W", "C", "R", "H", "S"], index=1)

        f5, f6, f7, f8 = st.columns(4)
        card4 = f5.selectbox("Franquicia (card4)", options=["visa", "mastercard", "american express", "discover"])
        card6 = f6.selectbox("Tipo Tarjeta (card6)", options=["credit", "debit"])
        card1 = f7.number_input("card1 (BIN/Emisor)", min_value=1000, max_value=20000, value=9500)
        d1 = f8.number_input("D1 (días historial tarjeta)", min_value=0.0, max_value=600.0, value=1.0)

        f9, f10, f11 = st.columns(3)
        c1 = f9.number_input("C1 (conteo dirección/tarjeta)", min_value=0.0, max_value=500.0, value=6.0)
        c2 = f10.number_input("C2 (conteo dispositivos)", min_value=0.0, max_value=500.0, value=5.0)
        c11 = f11.number_input("C11 (conteo frecuencia)", min_value=0.0, max_value=500.0, value=4.0)

        submitted = st.form_submit_button("⚡ Evaluar Transacción en Vivo")

    if submitted:
        hora_sin = math.sin(2.0 * math.pi * hour_of_day / 24.0)
        hora_cos = math.cos(2.0 * math.pi * hour_of_day / 24.0)
        payload = {
            "TransactionID": int(tx_id),
            "TransactionDT": 15_800_000,
            "TransactionAmt": float(tx_amt),
            "hora_sin": round(hora_sin, 6),
            "hora_cos": round(hora_cos, 6),
            "ProductCD": product_cd,
            "card1": float(card1),
            "card4": card4,
            "card6": card6,
            "C1": float(c1),
            "C2": float(c2),
            "C11": float(c11),
            "D1": float(d1),
        }
        headers = {"X-API-Key": api_key} if api_key.strip() else {}
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(f"{api_url.rstrip('/')}/predict", json=payload, headers=headers)
                resp.raise_for_status()
            st.session_state["last_soc_prediction"] = resp.json()["predictions"][0]
            # Limpiar campos de Supervisión Humana SOC en cada nueva evaluación
            st.session_state["hitl_nonce"] = st.session_state.get("hitl_nonce", 0) + 1
        except Exception as exc:
            st.error(
                f"No se pudo conectar con `{api_url.rstrip('/')}/predict`: {exc}. "
                "Verifica que el servicio `api` esté levantado."
            )

    pred = st.session_state.get("last_soc_prediction")
    if pred is not None:
        prob = float(pred["fraud_probability"])
        band = str(pred["decision_band"])

        r1, r2 = st.columns([1, 1.4])
        with r1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 2),
                    number={"suffix": "%"},
                    title={"text": f"Probabilidad de Fraude<br><b>{band}</b>"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": _band_color(band)},
                        "steps": [
                            {"range": [0, 35], "color": "#d8f3dc"},
                            {"range": [35, 72], "color": "#fff3b0"},
                            {"range": [72, 100], "color": "#ffccd5"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3}, "value": 72},
                    },
                )
            )
            fig_gauge.update_layout(height=320)
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.info(
                f"**Modelo:** `{pred['model_version']}` | "
                f"**Requiere 2FA/OTP:** `{pred['requires_2fa_otp']}` | "
                f"**Regla Ticket > $200:** `{pred['high_ticket_2fa_rule']}`"
            )

        with r2:
            reasons = pred.get("top_shap_reasons", [])
            if reasons:
                r_df = pd.DataFrame(reasons).iloc[::-1]
                fig_r = px.bar(
                    r_df,
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="direction",
                    color_discrete_map={
                        "increases_fraud_risk": "#e76f51",
                        "decreases_fraud_risk": "#2a9d8f",
                    },
                    hover_data=["feature_value"],
                    title="Top-5 Motivos Explicables SHAP para esta Transacción",
                )
                fig_r.update_layout(height=360)
                st.plotly_chart(fig_r, use_container_width=True)

        # Panel Human-in-the-Loop (Feedback Humano SOC)
        st.divider()
        st.subheader("👩‍💻 Supervisión Humana SOC (Human-in-the-Loop · D.S. N° 115-2025-PCM)")
        st.caption(
            "Registre la resolución del analista para auditoría de gobernanza y futura realimentación del modelo."
        )
        fb_c1, fb_c2 = st.columns([1, 2])
        hitl_nonce = st.session_state.get("hitl_nonce", 0)
        analyst_name = fb_c1.text_input(
            "Analista SOC",
            value="",
            placeholder="Ej. Luis Reyes",
            key=f"hitl_analyst_{hitl_nonce}",
        )
        analyst_comment = fb_c2.text_input(
            "Observación (opcional)",
            value="",
            placeholder="Ej. Cliente confirmó consumo por llamada / Tarjeta reportada",
            key=f"hitl_comment_{hitl_nonce}",
        )

        btn_c1, btn_c2, _ = st.columns([1.2, 1.3, 2.5])
        chosen_label: str | None = None
        if btn_c1.button("🚨 Confirmar Fraude", type="primary", use_container_width=True):
            chosen_label = "FRAUDE_CONFIRMADO"
        if btn_c2.button("✅ Marcar Falso Positivo", use_container_width=True):
            chosen_label = "FALSO_POSITIVO"

        if chosen_label is not None:
            fb_payload = {
                "transaction_id": pred.get("transaction_id"),
                "fraud_probability": prob,
                "decision_band": band,
                "model_version": pred.get("model_version", "unknown"),
                "human_label": chosen_label,
                "analyst_name": analyst_name,
                "comment": analyst_comment,
            }
            headers = {"X-API-Key": api_key} if api_key.strip() else {}
            try:
                with httpx.Client(timeout=10.0) as client:
                    fb_resp = client.post(
                        f"{api_url.rstrip('/')}/feedback",
                        json=fb_payload,
                        headers=headers,
                    )
                    fb_resp.raise_for_status()
                fb_data = fb_resp.json()
                n8n_msg = " y enviado a n8n/Sheets" if fb_data.get("forwarded_to_n8n") else ""
                st.success(
                    f"Feedback registrado: **{chosen_label}** para TX `{pred.get('transaction_id')}` "
                    f"(guardado en `human_feedback.jsonl`{n8n_msg})."
                )
            except Exception as exc:
                st.error(f"No se pudo registrar el feedback en `/feedback`: {exc}")

    # Historial reciente de decisiones humanas SOC
    st.divider()
    st.subheader("📋 Historial Reciente de Decisiones Humanas SOC")
    headers_hist = {"X-API-Key": api_key} if api_key.strip() else {}
    try:
        with httpx.Client(timeout=5.0) as client:
            h_resp = client.get(f"{api_url.rstrip('/')}/feedback/recent?limit=15", headers=headers_hist)
            if h_resp.status_code == 200:
                items = h_resp.json().get("items", [])
                if items:
                    hist_df = pd.DataFrame(items)[
                        [
                            "timestamp_utc",
                            "transaction_id",
                            "fraud_probability_pct",
                            "decision_band",
                            "human_label",
                            "analyst_name",
                            "comment",
                        ]
                    ]
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)
                else:
                    st.info("Aún no hay resoluciones humanas registradas. Evalúe una transacción y pulse un botón arriba.")
    except Exception:
        st.caption("Historial en vivo disponible cuando `izipay-mlops-api` está accesible.")
