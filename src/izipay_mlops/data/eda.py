"""Análisis Exploratorio de Datos (EDA) reproducible con resumen JSON, Markdown y PNGs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from izipay_mlops.logging_config import get_logger
from izipay_mlops.settings import SettingsBundle

logger = get_logger("data.eda")


def run_eda(df: pd.DataFrame, settings: SettingsBundle) -> tuple[dict[str, Any], Path]:
    """Genera `eda_summary.json`, `eda_report.md` y gráficos PNG en `reports/eda/`."""
    schema = settings.config.schema_cfg
    eda_cfg = settings.config.eda
    out_dir = settings.resolve_path(eda_cfg.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_col = schema.target_column
    amt_col = schema.amount_column
    log_amt_col = schema.log_amount_column
    time_col = schema.time_column

    plot_df = df
    if len(df) > eda_cfg.max_sample_plot:
        plot_df = df.sample(n=eda_cfg.max_sample_plot, random_state=settings.config.project.random_state)

    sns.set_theme(style="whitegrid")
    generated_plots: list[str] = []

    # 1. Distribución de isFraud
    if target_col in plot_df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df[target_col].value_counts().sort_index()
        ax.bar(["Legítima (0)", "Fraude (1)"], [counts.get(0, 0), counts.get(1, 0)], color=["#2a9d8f", "#e76f51"])
        ax.set_title("Distribución de la variable objetivo (isFraud)")
        ax.set_ylabel("Número de transacciones")
        for idx, val in enumerate([counts.get(0, 0), counts.get(1, 0)]):
            ax.text(idx, val, f"{val:,}\n({val / max(len(df), 1):.2%})", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        p1 = out_dir / "isfraud_distribution.png"
        fig.savefig(p1, dpi=120)
        plt.close(fig)
        generated_plots.append(p1.name)

    # 2. Distribución de log_TransactionAmt por clase
    if target_col in plot_df.columns and (log_amt_col in plot_df.columns or amt_col in plot_df.columns):
        log_vals = (
            plot_df[log_amt_col]
            if log_amt_col in plot_df.columns
            else np.log1p(plot_df[amt_col].clip(lower=0.0))
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.kdeplot(x=log_vals[plot_df[target_col] == 0], label="Legítima (0)", fill=True, alpha=0.4, ax=ax)
        sns.kdeplot(x=log_vals[plot_df[target_col] == 1], label="Fraude (1)", fill=True, alpha=0.4, ax=ax)
        ax.set_title("Distribución de log_TransactionAmt por clase")
        ax.set_xlabel("log(1 + TransactionAmt)")
        ax.legend()
        fig.tight_layout()
        p2 = out_dir / "log_amount_by_class.png"
        fig.savefig(p2, dpi=120)
        plt.close(fig)
        generated_plots.append(p2.name)

    # 3. Tasa de fraude por ProductCD
    fraud_by_product: dict[str, float] = {}
    if "ProductCD" in df.columns and target_col in df.columns:
        grp = df.groupby("ProductCD", dropna=False)[target_col].mean().sort_values(ascending=False)
        fraud_by_product = {str(k): round(float(v), 5) for k, v in grp.items()}
        fig, ax = plt.subplots(figsize=(7, 4))
        grp.plot(kind="bar", color="#264653", ax=ax)
        ax.set_title("Tasa de fraude por ProductCD")
        ax.set_ylabel("Tasa de fraude")
        ax.set_xlabel("ProductCD")
        fig.tight_layout()
        p3 = out_dir / "fraud_rate_by_productcd.png"
        fig.savefig(p3, dpi=120)
        plt.close(fig)
        generated_plots.append(p3.name)

    # 4. Tasa de fraude por card4
    fraud_by_card4: dict[str, float] = {}
    if "card4" in df.columns and target_col in df.columns:
        grp_c4 = df.groupby("card4", dropna=False)[target_col].mean().sort_values(ascending=False)
        fraud_by_card4 = {str(k): round(float(v), 5) for k, v in grp_c4.items()}
        fig, ax = plt.subplots(figsize=(7, 4))
        grp_c4.plot(kind="bar", color="#457b9d", ax=ax)
        ax.set_title("Tasa de fraude por franquicia (card4)")
        ax.set_ylabel("Tasa de fraude")
        ax.set_xlabel("card4")
        fig.tight_layout()
        p4 = out_dir / "fraud_rate_by_card4.png"
        fig.savefig(p4, dpi=120)
        plt.close(fig)
        generated_plots.append(p4.name)

    # 5. Tasa de fraude por hora del día
    fraud_by_hour: dict[int, float] = {}
    if time_col in df.columns and target_col in df.columns:
        hours = ((df[time_col] % 86_400) // 3600).astype(int)
        grp_h = df.groupby(hours)[target_col].mean()
        fraud_by_hour = {int(k): round(float(v), 5) for k, v in grp_h.items()}
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(grp_h.index, grp_h.values, marker="o", color="#e76f51")
        ax.set_title("Tasa de fraude por hora del día")
        ax.set_xlabel("Hora (0-23)")
        ax.set_ylabel("Tasa de fraude")
        ax.set_xticks(range(0, 24, 2))
        fig.tight_layout()
        p5 = out_dir / "fraud_rate_by_hour.png"
        fig.savefig(p5, dpi=120)
        plt.close(fig)
        generated_plots.append(p5.name)

    # Resumen JSON
    fraud_rate = float(df[target_col].mean()) if target_col in df.columns and len(df) > 0 else 0.0
    amt_stats: dict[str, float] = {}
    if amt_col in df.columns:
        desc = df[amt_col].describe(percentiles=[0.5, 0.9, 0.99])
        amt_stats = {k: round(float(v), 4) for k, v in desc.items()}

    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "fraud_rate": round(fraud_rate, 6),
        "fraud_count": int(df[target_col].sum()) if target_col in df.columns else 0,
        "legitimate_count": int((df[target_col] == 0).sum()) if target_col in df.columns else 0,
        "amount_stats": amt_stats,
        "fraud_rate_by_productcd": fraud_by_product,
        "fraud_rate_by_card4": fraud_by_card4,
        "fraud_rate_by_hour": fraud_by_hour,
        "top_missing_columns": {
            col: round(float(ratio), 4)
            for col, ratio in df.isna().mean().sort_values(ascending=False).head(10).items()
            if ratio > 0
        },
        "generated_plots": generated_plots,
    }

    json_path = out_dir / "eda_summary.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    # Reporte Markdown
    md_lines = [
        "# Reporte EDA — izipay-mlops",
        "",
        f"- **Fecha UTC**: `{summary['timestamp_utc']}`",
        f"- **Transacciones**: `{summary['row_count']:,}`",
        f"- **Columnas**: `{summary['column_count']}`",
        f"- **Tasa de fraude (`isFraud == 1`)**: `{summary['fraud_rate']:.2%}` ({summary['fraud_count']:,} fraudes)",
        "",
        "## Tasa de fraude por `ProductCD`",
        "",
        "| ProductCD | Tasa de fraude |",
        "|---|---|",
    ]
    for k, v in fraud_by_product.items():
        md_lines.append(f"| `{k}` | `{v:.2%}` |")

    md_lines.extend(
        [
            "",
            "## Tasa de fraude por `card4`",
            "",
            "| card4 | Tasa de fraude |",
            "|---|---|",
        ]
    )
    for k, v in fraud_by_card4.items():
        md_lines.append(f"| `{k}` | `{v:.2%}` |")

    md_lines.extend(["", "## Gráficos generados", ""])
    for plot_name in generated_plots:
        md_lines.append(f"- `{plot_name}`")

    md_path = out_dir / "eda_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    logger.info("EDA generado en %s (%d gráficos PNG)", out_dir, len(generated_plots))
    return summary, json_path
