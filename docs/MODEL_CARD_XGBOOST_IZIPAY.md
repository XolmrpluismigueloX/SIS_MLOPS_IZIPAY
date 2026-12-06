# Model Card — Sistema de Detección de Fraude Izipay (`izipay-mlops`)

> **Marco normativo de referencia:** Lineamiento **OFIS-GML-P07**, **D.S. N° 115-2025-PCM** (Reglamento de la Ley N° 31814 — IA de Riesgo Alto), **Ley N° 29733** (Protección de Datos Personales), **EU AI Act (Art. 50)** y **NTP-ISO/IEC 42001:2025**.

---

## 1. Identificación del Modelo

| Campo | Especificación |
|---|---|
| **Nombre del Modelo** | `izipay-mlops` · Detector Supervisado de Fraude en Medios de Pago |
| **Versión Champion Vigente** | `v20261129_055145` |
| **Algoritmo** | `xgboost.XGBClassifier` (*Gradient Boosted Decision Trees*, `tree_method="hist"`, `objective="binary:logistic"`) |
| **Tipo de Problema** | Clasificación binaria probabilística altamente desbalanceada (`isFraud` $\in \{0, 1\}$, tasa base $\approx 3.50\%$) |
| **Propietario Técnico / Negocio** | Equipo de Ingeniería de Datos & MLOps / SOC Antifraude Izipay |
| **Repositorio y Trazabilidad** | `https://github.com/XolmrpluismigueloX/SIS_MLOPS_IZIPAY` (CI/CD GitHub Actions) |
| **Artefactos Serializados** | `s3://programacion-ciencia-datos-g3/models/champion/` (`xgb_model.ubj`, `model_bundle.joblib`, `metadata.json`) |

---

## 2. Uso Previsto y Alcance Operativo

### 2.1. Uso previsto
Estimar en tiempo real (`POST /predict`) y en lote (`python main.py predict`) la probabilidad de fraude $\hat{p} = P(\text{isFraud}=1 \mid X)$ de transacciones con tarjeta procesadas por Izipay, traduciéndola en **3 bandas operativas** con explicabilidad individual **SHAP**:

| Banda Operativa | Umbral de Probabilidad | Acción de Negocio Izipay |
|---|---|---|
| **`FAST_TRACK`** | $\hat{p} < 0.35$ | Aprobación automática sin fricción para el cliente. |
| **`MITIGACION_2FA_OTP`** | $0.35 \le \hat{p} < 0.72$ | Desafío adaptativo **2FA/OTP** sin rechazo directo (obligatorio en tickets $> \$200$). |
| **`RECHAZO_PREVENTIVO_SOC`** | $\hat{p} \ge 0.72$ | Bloqueo preventivo, alerta instantánea al SOC (Telegram + Correo + Google Sheets) con **Top-5 motivos SHAP**. |

### 2.2. Usos fuera de alcance (prohibidos)
- No debe utilizarse para evaluación crediticia, perfilamiento comercial, fijación de precios ni decisiones automatizadas irreversibles sin supervisión humana (Human-in-the-Loop).
- No procesa ni registra PAN completo, CVV ni datos personales identificables (PII), en estricto cumplimiento de la Ley N° 29733 y PCI-DSS.

---

## 3. Datos de Entrenamiento, Características y Prevención de Fuga

- **Fuente oficial**: Capa Silver del Lakehouse en MinIO (`programacion-ciencia-datos-g3/silver/transactions_silver.parquet`, ~28.0 MiB, **590,540 transacciones**, 40 columnas limpias generadas diariamente por Apache Airflow `izipay_medallion_rag_dag`).
- **Partición estrictamente temporal** (ordenada por `TransactionDT`, **nunca aleatoria**):
  - **Train**: 70% (~413,378 tx)
  - **Validación** (*early stopping* 50 rondas): 15% (~88,581 tx)
  - **Test Holdout Temporal**: 15% (**88,581 tx**)
- **Ingeniería sin fuga de datos (56 features finales)**:
  - Columnas excluidas obligatoriamente de `X`: `TransactionID`, `TransactionDT`, `isFraud`.
  - `FeatureEngineer` (`is_high_ticket_200`, `amt_to_card1_mean_ratio`, `amt_x_hora_sin`, `amt_x_hora_cos`, `c_counts_sum`, `c_counts_max`, `d_deltas_min`) y `TabularPreprocessor` (medianas numéricas + One-Hot categórico) ajustados **únicamente sobre Train** y empaquetados dentro de `model_bundle.joblib`.
- **Manejo de desbalanceo**: `scale_pos_weight = N_neg / N_pos` calculado dinámicamente sobre Train.

---

## 4. Desempeño Cuantitativo Verificado (Holdout Temporal — 88,581 tx)

| Métrica | Valor Real (`v20261129_055145`) | Criterio de Gobernanza |
|---|---:|---|
| **AUC-ROC** | **`0.8795`** | **CUMPLE** (umbral mínimo $\ge 0.85$) |
| **PR-AUC (Average Precision)** | **`0.4637`** | Referencia principal en desbalanceo extremo (3.50%) |
| **Recall en Fraude (@0.50)** | **`60.01%`** | `TP = 1,850` / `FN = 1,233` |
| **Error de Inclusión FPR (@0.50)** | **`6.96%`** | `TN = 79,547` / `FP = 5,951` |
| **Precision (@0.50) / F1-Score** | **`23.71%` / `0.3399`** | Evaluado contra Dummy Stratified y LogisticRegression balanceada |
| **Brier Score** | **`0.0635`** | Probabilidades bien calibradas ($< 0.10$) |
| **Drift PSI (Train vs. Holdout)** | **`0.0048`** | **ESTABLE** ($< 0.25$; `alerta_critica = False`) |

---

## 5. Explicabilidad, Auditoría de Sesgos y Supervisión Humana

- **Explicabilidad global y local (`shap.TreeExplainer`)**:
  - Global: gráfico *SHAP Beeswarm* (`reports/evaluation/shap_summary.png`) y Top-15 impacto medio absoluto `|SHAP|` en el Dashboard SOC (`:8502`).
  - Individual: cada respuesta de `POST /predict` y cada alerta SOC en Telegram/Correo/Sheets incluye los **Top-5 motivos SHAP** (ej. detección de *card testing* en TX `990002` de \$30.00 con 97.33% impulsado por `C1`, `C13`, `C11`, `C5`, `C14`).
- **Auditoría de Sesgo y Equidad por Subgrupos**:
  - `evaluator.py` evalúa sistemáticamente `AUC-ROC`, `Recall` y `FPR (Error de Inclusión)` por **`ProductCD`**, **`card4`** (franquicia), **`card6`** (débito/crédito) y **`amount_bucket`** (`<= $50`, `$50–$200`, `> $200`), disparando `fairness_fpr_alert = true` si la brecha máxima de FPR entre subgrupos supera el **15%**.
- **Supervisión Humana (Human-in-the-Loop)**:
  - El Dashboard SOC (`:8502`) incorpora botones **`Confirmar Fraude`** (`FRAUDE_CONFIRMADO`) y **`Marcar Falso Positivo`** (`FALSO_POSITIVO`) conectados a `POST /feedback`, persistiendo las resoluciones humanas en `reports/monitoring/human_feedback.jsonl` y en Google Sheets (`Feedback_Humano_SOC`) para auditoría y reentrenamiento futuro.

---

## 6. Monitoreo Continuo, Gobernanza y Limitaciones Conocidas

- **Regla de alerta crítica (bucle cerrado `WF-1B`)**:
  `alerta_critica = (psi > 0.25) or (auc_roc < 0.85) or (tasa_fraude > 0.05)`
- **Compuerta Champion/Challenger**: ningún modelo nuevo se promueve a producción salvo que alcance `AUC-ROC >= 0.85` y supere o iguale al *champion* vigente.
- **Limitaciones conocidas**:
  1. Entrenado con características transaccionales anonimizadas de Silver (sin enriquecimiento aún con señales de dispositivo de `train_identity`).
  2. La búsqueda exhaustiva de hiperparámetros con Optuna (`--optimize`) sobre las 590k filas está implementada pero pendiente de corrida productiva programada.
  3. El desempeño ante modalidades de fraude inéditas depende del reentrenamiento periódico con las etiquetas humanas confirmadas por el SOC.
