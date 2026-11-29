"""Cálculo de Population Stability Index (PSI) y test Kolmogorov-Smirnov (KS)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from izipay_mlops.logging_config import get_logger

logger = get_logger("monitoring.data_drift")


def compute_psi(
    reference: np.ndarray | pd.Series,
    current: np.ndarray | pd.Series,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Calcula el Population Stability Index (PSI) entre distribución de referencia y actual."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy(dtype=np.float64)
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy(dtype=np.float64)

    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_pct = np.maximum(ref_counts / max(len(ref), 1), eps)
    cur_pct = np.maximum(cur_counts / max(len(cur), 1), eps)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi, 0.0), 6)


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    key_features: list[str],
    bins: int = 10,
    psi_threshold: float = 0.25,
    ks_pvalue_threshold: float = 0.01,
) -> dict[str, Any]:
    """Calcula PSI y test KS de dos muestras sobre las features clave presentes."""
    feature_metrics: dict[str, dict[str, Any]] = {}
    psi_values: list[float] = []

    for col in key_features:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_s = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur_s = pd.to_numeric(current_df[col], errors="coerce").dropna()
        if len(ref_s) < 2 or len(cur_s) < 2:
            continue

        psi_val = compute_psi(ref_s, cur_s, bins=bins)
        ks_res = ks_2samp(ref_s.to_numpy(), cur_s.to_numpy())
        ks_stat = round(float(ks_res.statistic), 6)
        ks_pval = round(float(ks_res.pvalue), 6)

        feature_metrics[col] = {
            "psi": psi_val,
            "psi_alert": bool(psi_val > psi_threshold),
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pval,
            "ks_drift_detected": bool(ks_pval < ks_pvalue_threshold),
        }
        psi_values.append(psi_val)

    primary_psi = (
        feature_metrics["log_TransactionAmt"]["psi"]
        if "log_TransactionAmt" in feature_metrics
        else (max(psi_values) if psi_values else 0.0)
    )
    max_psi = max(psi_values) if psi_values else 0.0

    logger.info(
        "Drift calculado sobre %d features: primary_psi=%.4f, max_psi=%.4f",
        len(feature_metrics),
        primary_psi,
        max_psi,
    )
    return {
        "primary_psi": round(float(primary_psi), 6),
        "max_psi": round(float(max_psi), 6),
        "psi_threshold": psi_threshold,
        "ks_pvalue_threshold": ks_pvalue_threshold,
        "features": feature_metrics,
    }
