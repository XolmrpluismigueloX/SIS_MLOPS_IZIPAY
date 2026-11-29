"""Generador de dataset sintético realista con esquema Silver de Izipay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from izipay_mlops.logging_config import get_logger

logger = get_logger("data.synthetic")


def generate_synthetic_silver_dataset(
    output_path: Path,
    n_rows: int = 10_000,
    fraud_rate: float = 0.035,
    random_state: int = 42,
) -> pd.DataFrame:
    """Genera un Parquet sintético con el esquema exacto de `transactions_silver.parquet`.

    Produce ~3.5% de fraude con patrones realistas (montos elevados, horarios nocturnos,
    productos riesgosos, anomalías en conteos C* y deltas D*) para pruebas locales y E2E.
    """
    rng = np.random.default_rng(random_state)

    transaction_id = np.arange(2_987_000, 2_987_000 + n_rows, dtype=np.int64)
    # Orden estrictamente creciente en tiempo (~180 días en segundos)
    dt_steps = rng.exponential(scale=1500.0, size=n_rows)
    transaction_dt = np.cumsum(np.maximum(dt_steps, 1.0)).astype(np.int64) + 86_400

    # Hora del día en [0, 24)
    hours = (transaction_dt % 86_400) / 3600.0
    hora_sin = np.sin(2.0 * np.pi * hours / 24.0)
    hora_cos = np.cos(2.0 * np.pi * hours / 24.0)

    product_cd = rng.choice(["W", "C", "R", "H", "S"], size=n_rows, p=[0.74, 0.12, 0.06, 0.05, 0.03])
    card4 = rng.choice(
        ["visa", "mastercard", "american express", "discover"],
        size=n_rows,
        p=[0.65, 0.30, 0.03, 0.02],
    )
    card6 = rng.choice(["debit", "credit"], size=n_rows, p=[0.74, 0.26])

    card1 = rng.integers(1000, 18500, size=n_rows).astype(np.float64)
    card2 = rng.integers(100, 600, size=n_rows).astype(np.float64)
    addr1 = rng.integers(100, 540, size=n_rows).astype(np.float64)

    # Montos con distribución log-normal
    log_amt_base = rng.normal(loc=4.2, scale=0.95, size=n_rows)
    transaction_amt = np.clip(np.exp(log_amt_base), 1.0, 5000.0).round(2)

    # Conteos C* y deltas D*
    c1 = rng.poisson(lam=2.5, size=n_rows).astype(np.float64)
    c2 = rng.poisson(lam=2.2, size=n_rows).astype(np.float64)
    c4 = rng.poisson(lam=0.8, size=n_rows).astype(np.float64)
    c5 = rng.poisson(lam=1.2, size=n_rows).astype(np.float64)
    c6 = rng.poisson(lam=1.8, size=n_rows).astype(np.float64)
    c7 = rng.poisson(lam=0.4, size=n_rows).astype(np.float64)
    c8 = rng.poisson(lam=0.9, size=n_rows).astype(np.float64)
    c9 = rng.poisson(lam=1.5, size=n_rows).astype(np.float64)
    c10 = rng.poisson(lam=0.7, size=n_rows).astype(np.float64)
    c11 = rng.poisson(lam=2.0, size=n_rows).astype(np.float64)
    c12 = rng.poisson(lam=0.5, size=n_rows).astype(np.float64)
    c13 = rng.poisson(lam=4.0, size=n_rows).astype(np.float64)
    c14 = rng.poisson(lam=1.9, size=n_rows).astype(np.float64)

    d1 = rng.exponential(scale=45.0, size=n_rows).round(1)
    d2 = np.maximum(d1 - rng.exponential(scale=10.0, size=n_rows), 0.0).round(1)
    d3 = rng.exponential(scale=12.0, size=n_rows).round(1)
    d4 = rng.exponential(scale=60.0, size=n_rows).round(1)
    d10 = rng.exponential(scale=55.0, size=n_rows).round(1)
    d15 = rng.exponential(scale=70.0, size=n_rows).round(1)

    # Señal realista de fraude calibrada para alcanzar la tasa objetivo (~3.5%)
    night_flag = ((hours >= 0.0) & (hours <= 5.5)).astype(np.float64)
    high_amt = (transaction_amt > 220.0).astype(np.float64)
    risky_prod = np.isin(product_cd, ["C", "S"]).astype(np.float64)
    credit_flag = (card6 == "credit").astype(np.float64)
    burst_c = ((c1 + c2 + c11) > 10).astype(np.float64)
    fresh_card = (d1 < 5.0).astype(np.float64)

    logits = (
        1.8 * high_amt
        + 1.6 * risky_prod
        + 1.2 * night_flag
        + 1.4 * burst_c
        + 1.3 * fresh_card
        + 0.7 * credit_flag
        + 0.65 * (np.log1p(transaction_amt) - 4.2)
        + 0.35 * c8
        - 0.015 * d10
        + rng.normal(0.0, 0.85, size=n_rows)
    )

    # Ajustar intercepto para igualar la tasa objetivo de fraude
    threshold = np.quantile(logits, 1.0 - fraud_rate)
    probs = 1.0 / (1.0 + np.exp(-(logits - threshold) * 1.8))
    # Muestrear y ajustar ligeramente para respetar tasa cercana a fraud_rate
    is_fraud = (rng.random(n_rows) < probs).astype(np.int8)
    # Asegurar que la tasa final esté en rango realista
    actual_rate = float(is_fraud.mean())
    if actual_rate < 0.015 or actual_rate > 0.08:
        is_fraud = (logits >= threshold).astype(np.int8)

    # Introducir pocos nulos realistas en columnas opcionales (nunca en ID/DT/isFraud)
    mask_card2 = rng.random(n_rows) < 0.02
    mask_addr1 = rng.random(n_rows) < 0.03
    mask_d2 = rng.random(n_rows) < 0.04
    card2[mask_card2] = np.nan
    addr1[mask_addr1] = np.nan
    d2[mask_d2] = np.nan

    log_transaction_amt = np.log1p(transaction_amt)
    amt_scaled = (log_transaction_amt - log_transaction_amt.mean()) / (
        log_transaction_amt.std() + 1e-8
    )

    df = pd.DataFrame(
        {
            "TransactionID": transaction_id,
            "TransactionDT": transaction_dt,
            "isFraud": is_fraud,
            "TransactionAmt": transaction_amt,
            "log_TransactionAmt": log_transaction_amt,
            "amt_scaled": amt_scaled,
            "hora_sin": hora_sin,
            "hora_cos": hora_cos,
            "ProductCD": product_cd,
            "card1": card1,
            "card2": card2,
            "card4": card4,
            "card6": card6,
            "addr1": addr1,
            "C1": c1,
            "C2": c2,
            "C4": c4,
            "C5": c5,
            "C6": c6,
            "C7": c7,
            "C8": c8,
            "C9": c9,
            "C10": c10,
            "C11": c11,
            "C12": c12,
            "C13": c13,
            "C14": c14,
            "D1": d1,
            "D2": d2,
            "D3": d3,
            "D4": d4,
            "D10": d10,
            "D15": d15,
        }
    )

    # Agregar columnas One-Hot de Silver (prod_*, card6_*)
    for prod in ["W", "C", "R", "H", "S"]:
        df[f"prod_{prod}"] = (df["ProductCD"] == prod).astype(np.int8)
    for c6 in ["debit", "credit"]:
        df[f"card6_{c6}"] = (df["card6"] == c6).astype(np.int8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    logger.info(
        "Dataset sintético generado en %s (%d filas, %d columnas, tasa fraude=%.2f%%)",
        output_path,
        len(df),
        len(df.columns),
        float(df["isFraud"].mean() * 100.0),
    )
    return df
