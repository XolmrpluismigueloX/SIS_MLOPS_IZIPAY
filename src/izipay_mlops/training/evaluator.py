"""Evaluación integral en Test holdout, baselines, bandas operativas Izipay y gráficos PNG."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle
from izipay_mlops.training.explainability import ShapExplainerService
from izipay_mlops.training.trainer import ModelStrategy

logger = get_logger("training.evaluator")


def _compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "auc_roc": round(float(roc_auc_score(y_true, probs)), 6),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 6),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 6),
        "fpr_inclusion_error": round(fpr, 6),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _evaluate_operational_bands(
    y_true: np.ndarray,
    probs: np.ndarray,
    fast_track_th: float,
    soc_reject_th: float,
) -> dict[str, Any]:
    total = max(len(y_true), 1)
    total_frauds = max(int(np.sum(y_true == 1)), 1)

    bands = {
        "FAST_TRACK": probs < fast_track_th,
        "MITIGACION_2FA_OTP": (probs >= fast_track_th) & (probs < soc_reject_th),
        "RECHAZO_PREVENTIVO_SOC": probs >= soc_reject_th,
    }
    summary: dict[str, Any] = {}
    for name, mask in bands.items():
        count = int(np.sum(mask))
        frauds = int(np.sum(y_true[mask] == 1)) if count > 0 else 0
        summary[name] = {
            "count": count,
            "share_of_volume": round(count / total, 6),
            "fraud_count": frauds,
            "fraud_rate_in_band": round(frauds / count, 6) if count > 0 else 0.0,
            "fraud_capture_share": round(frauds / total_frauds, 6),
        }
    return summary


def _evaluate_subgroup_fairness(
    y_true: np.ndarray,
    probs: np.ndarray,
    raw_test_df: pd.DataFrame | None,
    threshold: float = 0.50,
    min_group_size: int = 30,
) -> dict[str, Any]:
    """Evalúa desempeño y posible sesgo/disparidad (Recall y FPR) por subgrupos operativos."""
    if raw_test_df is None or len(raw_test_df) != len(y_true):
        return {}

    preds = (probs >= threshold).astype(int)
    df_eval = raw_test_df.reset_index(drop=True).copy()

    # Crear tramo de monto alineado a regla de negocio > $200
    if "TransactionAmt" in df_eval.columns:
        amt = pd.to_numeric(df_eval["TransactionAmt"], errors="coerce").fillna(0.0)
        df_eval["amount_bucket"] = pd.cut(
            amt,
            bins=[-0.01, 50.0, 200.0, float("inf")],
            labels=["<= $50", "$50 - $200", "> $200"],
        ).astype(str)

    dimensions = [col for col in ("ProductCD", "card4", "card6", "amount_bucket") if col in df_eval.columns]
    report: dict[str, Any] = {}

    for dim in dimensions:
        groups: dict[str, Any] = {}
        fprs: list[float] = []
        recalls: list[float] = []

        series = df_eval[dim].astype("string").fillna("__MISSING__")
        for group_val in sorted(series.unique().tolist()):
            mask = (series == group_val).to_numpy()
            n_grp = int(np.sum(mask))
            if n_grp < min_group_size:
                continue
            y_g = y_true[mask]
            p_g = probs[mask]
            pred_g = preds[mask]

            tn, fp, fn, tp = confusion_matrix(y_g, pred_g, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            auc_val = float(roc_auc_score(y_g, p_g)) if len(np.unique(y_g)) >= 2 else None

            groups[str(group_val)] = {
                "count": n_grp,
                "fraud_count": int(np.sum(y_g == 1)),
                "fraud_rate": round(float(np.mean(y_g)), 6),
                "auc_roc": round(auc_val, 6) if auc_val is not None else None,
                "recall": round(recall, 6),
                "fpr_inclusion_error": round(fpr, 6),
                "alert_rate": round(float(np.mean(pred_g)), 6),
            }
            fprs.append(fpr)
            if (tp + fn) > 0:
                recalls.append(recall)

        max_fpr_gap = round(float(max(fprs) - min(fprs)), 6) if len(fprs) >= 2 else 0.0
        max_recall_gap = round(float(max(recalls) - min(recalls)), 6) if len(recalls) >= 2 else 0.0
        report[dim] = {
            "groups": groups,
            "max_fpr_gap": max_fpr_gap,
            "max_recall_gap": max_recall_gap,
            "fairness_fpr_alert": bool(max_fpr_gap > 0.15),
        }

    return report


def evaluate_model(
    strategy: ModelStrategy,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    settings: SettingsBundle,
    version: str = "latest",
    generate_shap: bool = True,
    raw_test_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], Path]:
    """Evalúa XGBoost vs. baselines, analiza bandas Izipay y genera gráficos PNG + SHAP."""
    eval_dir = settings.resolve_path(settings.config.training.evaluation_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    y_test_arr = np.asarray(y_test, dtype=int)
    probs = strategy.predict_proba(X_test)

    rules = settings.config.business_rules
    metrics_default = _compute_binary_metrics(y_test_arr, probs, threshold=0.50)
    metrics_soc = _compute_binary_metrics(y_test_arr, probs, threshold=rules.soc_reject_threshold)
    metrics_mitigation = _compute_binary_metrics(y_test_arr, probs, threshold=rules.fast_track_threshold)
    band_analysis = _evaluate_operational_bands(
        y_test_arr,
        probs,
        fast_track_th=rules.fast_track_threshold,
        soc_reject_th=rules.soc_reject_threshold,
    )
    subgroup_fairness = _evaluate_subgroup_fairness(
        y_true=y_test_arr,
        probs=probs,
        raw_test_df=raw_test_df,
        threshold=0.50,
    )

    # Baselines de referencia: DummyClassifier estratificado y LogisticRegression balanceada
    dummy = DummyClassifier(strategy="stratified", random_state=settings.config.project.random_state)
    dummy.fit(X_train, y_train)
    dummy_probs = dummy.predict_proba(X_test)[:, 1]
    dummy_metrics = _compute_binary_metrics(y_test_arr, dummy_probs, threshold=0.50)

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=settings.config.project.random_state,
        ),
    )
    logreg.fit(X_train, y_train)
    logreg_probs = logreg.predict_proba(X_test)[:, 1]
    logreg_metrics = _compute_binary_metrics(y_test_arr, logreg_probs, threshold=0.50)

    # Gráficos PNG
    generated_plots: list[str] = []

    # 1. Curva ROC
    fpr_curve, tpr_curve, _ = roc_curve(y_test_arr, probs)
    lr_fpr, lr_tpr, _ = roc_curve(y_test_arr, logreg_probs)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(fpr_curve, tpr_curve, label=f"XGBoost (AUC={metrics_default['auc_roc']:.4f})", linewidth=2)
    ax.plot(lr_fpr, lr_tpr, label=f"LogReg Balanceada (AUC={logreg_metrics['auc_roc']:.4f})", linestyle="--")
    ax.plot([0, 1], [0, 1], "k:", label="Aleatorio (AUC=0.50)")
    ax.set_title("Curva ROC — Test Holdout")
    ax.set_xlabel("False Positive Rate (Error de Inclusión)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_path = eval_dir / "roc_curve.png"
    fig.savefig(roc_path, dpi=130)
    plt.close(fig)
    generated_plots.append(roc_path.name)

    # 2. Curva Precision-Recall
    prec_curve, rec_curve, _ = precision_recall_curve(y_test_arr, probs)
    lr_prec, lr_rec, _ = precision_recall_curve(y_test_arr, logreg_probs)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(rec_curve, prec_curve, label=f"XGBoost (PR-AUC={metrics_default['pr_auc']:.4f})", linewidth=2)
    ax.plot(lr_rec, lr_prec, label=f"LogReg Balanceada (PR-AUC={logreg_metrics['pr_auc']:.4f})", linestyle="--")
    ax.set_title("Curva Precision-Recall — Test Holdout")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    fig.tight_layout()
    pr_path = eval_dir / "pr_curve.png"
    fig.savefig(pr_path, dpi=130)
    plt.close(fig)
    generated_plots.append(pr_path.name)

    # 3. Matriz de confusión (umbral SOC 0.72)
    cm = np.array(
        [
            [metrics_soc["confusion_matrix"]["tn"], metrics_soc["confusion_matrix"]["fp"]],
            [metrics_soc["confusion_matrix"]["fn"], metrics_soc["confusion_matrix"]["tp"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legítima (0)", "Bloqueo SOC (1)"])
    ax.set_yticklabels(["Real Legítima (0)", "Real Fraude (1)"])
    ax.set_title(f"Matriz de Confusión (umbral SOC >= {rules.soc_reject_threshold:.2f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=11)
    fig.tight_layout()
    cm_path = eval_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=130)
    plt.close(fig)
    generated_plots.append(cm_path.name)

    # 4. Importancia de variables XGBoost
    feature_importances = strategy.get_feature_importances(list(X_test.columns))
    top_20 = list(feature_importances.items())[:20]
    if top_20:
        names = [k for k, _ in reversed(top_20)]
        vals = [v for _, v in reversed(top_20)]
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(names, vals, color="#2a9d8f")
        ax.set_title("Top-20 Importancia de Variables (XGBoost)")
        ax.set_xlabel("Importancia (Gain / Weight)")
        fig.tight_layout()
        fi_path = eval_dir / "feature_importance.png"
        fig.savefig(fi_path, dpi=130)
        plt.close(fig)
        generated_plots.append(fi_path.name)

    # 5. Explicabilidad SHAP (TreeExplainer)
    shap_importance: dict[str, float] = {}
    if generate_shap:
        shap_service = ShapExplainerService(strategy.estimator, list(X_test.columns))
        shap_importance, shap_path = shap_service.generate_global_summary(
            X_test,
            output_dir=eval_dir,
            max_samples=settings.config.training.shap_max_samples,
            random_state=settings.config.project.random_state,
        )
        generated_plots.append(shap_path.name)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model_version": version,
        "algorithm": strategy.name,
        "test_rows": int(len(y_test_arr)),
        "test_fraud_rate": round(float(y_test_arr.mean()), 6),
        "governance_min_auc_roc": settings.config.governance.min_auc_roc,
        "meets_governance_auc": bool(metrics_default["auc_roc"] >= settings.config.governance.min_auc_roc),
        "metrics": metrics_default,
        "metrics_at_mitigation_threshold": metrics_mitigation,
        "metrics_at_soc_threshold": metrics_soc,
        "operational_bands": band_analysis,
        "subgroup_fairness": subgroup_fairness,
        "baselines": {
            "dummy_stratified": dummy_metrics,
            "logistic_regression_balanced": logreg_metrics,
        },
        "top_feature_importances": dict(list(feature_importances.items())[:20]),
        "top_shap_importances": dict(list(shap_importance.items())[:20]),
        "generated_plots": generated_plots,
    }

    report_path = eval_dir / "evaluation_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Evaluación completada: AUC-ROC=%.4f, PR-AUC=%.4f, Recall@0.5=%.4f, FPR@0.5=%.4f -> %s",
        metrics_default["auc_roc"],
        metrics_default["pr_auc"],
        metrics_default["recall"],
        metrics_default["fpr_inclusion_error"],
        report_path,
    )
    return report, report_path
