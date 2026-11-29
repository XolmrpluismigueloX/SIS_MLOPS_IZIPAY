# izipay-mlops

Sistema MLOps de extremo a extremo para **detección de fraude en medios de pago (Izipay)** basado en aprendizaje supervisado (**XGBoost Classifier**), diseñado como un monolito modular en Python integrado con el ecosistema productivo en VPS (**MinIO, Apache Airflow, n8n WF-1B, Qdrant y FastAPI**).

## Arquitectura y patrones de diseño

- **Monolito modular (`src/izipay_mlops`)**: separación estricta por dominio (`data`, `features`, `training`, `persistence`, `inference`, `monitoring`, `pipelines`, `api`).
- **Patrones implementados**:
  - **Pipeline + Dependency Injection**: `Pipeline`, `PipelineStep`, `PipelineContext`.
  - **Strategy + Factory**: `ModelStrategy` $\rightarrow$ `XGBoostClassifierStrategy` y `ModelFactory` (extensible a LightGBM / RandomForest desde `config/config.yaml`).
  - **Repository**: `LocalParquetRepository` y `MinioParquetRepository` tras `ParquetRepository`.
  - **Adapter**: `MinioStorage` (boto3), `MinioModelStore` y `N8nWebhookNotifier`.
  - **Configuration**: comportamiento versionado en `config/config.yaml` y `config/hyperparameters.yaml`; secretos exclusivamente en `.env`.

## Metodología de modelado y reglas de negocio Izipay

- **Algoritmo**: `xgboost.XGBClassifier` (`objective="binary:logistic"`, `tree_method="hist"`, `eval_metric="aucpr"`).
- **Desbalanceo**: `scale_pos_weight = N_neg / N_pos` calculado dinámicamente sobre Train.
- **Partición estrictamente temporal**: ordenada por `TransactionDT` (Train 70% $\rightarrow$ Validación 15% $\rightarrow$ Test holdout 15%). Nunca aleatoria.
- **Cero fuga de datos**: `TransactionID`, `TransactionDT` e `isFraud` nunca entran en `X`; `FeatureEngineer` y `TabularPreprocessor` se ajustan únicamente sobre Train y se serializan dentro de `model_bundle.joblib`.
- **Política de 3 bandas operativas**:
  - `prob < 0.35`: **`FAST_TRACK`** (aprobación automática sin fricción).
  - `0.35 <= prob < 0.72`: **`MITIGACION_2FA_OTP`** (desafío adaptativo 2FA/OTP, especialmente en tickets > \$200).
  - `prob >= 0.72`: **`RECHAZO_PREVENTIVO_SOC`** (bloqueo preventivo + Top-5 motivos explicables **SHAP**).
- **Gobernanza**: promoción a `champion` únicamente si `AUC-ROC >= 0.85` y supera (o iguala sin champion previo) al champion actual. Alerta crítica en monitoreo cuando `(psi > 0.25) or (auc_roc < 0.85) or (tasa_fraude > 0.05)`.

## Instalación y uso local (Windows / Linux)

```bash
# 1. Crear entorno virtual e instalar en modo editable con dependencias dev
python -m venv .venv
.venv\Scripts\activate          # En Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Copiar plantilla de entorno (para modo local no requiere credenciales MinIO)
copy .env.example .env          # En Linux/macOS: cp .env.example .env

# 3. Generar dataset sintético realista (~10,000 filas, ~3.5% fraude)
python main.py seed

# 4. Ejecutar el pipeline completo de punta a punta con EDA
python main.py pipeline --eda

# 5. Levantar la API de scoring en tiempo real en puerto 8010
python main.py serve
```

### Comandos CLI individuales

```bash
python main.py seed                          # Genera Parquet sintético con esquema Silver Izipay
python main.py ingest                        # Lee silver/transactions_silver.parquet (MinIO o local)
python main.py validate                      # Valida calidad y genera reports/validation/validation_report.json
python main.py eda                           # Genera eda_summary.json, eda_report.md y gráficos PNG
python main.py preprocess                    # Limpieza defensiva y tipado hacia datasets/interim/
python main.py features                      # Split temporal + ingeniería de características sin fuga
python main.py optimize --n-trials 30        # Optimización Optuna (TPE + MedianPruner + TimeSeriesSplit)
python main.py train                         # Entrenamiento XGBClassifier + UBJSON (.ubj) + Joblib (.joblib)
python main.py evaluate                      # Test holdout, baselines, bandas Izipay y gráficos SHAP/ROC/PR
python main.py register                      # Registro champion/challenger local (+ --upload-minio opcional)
python main.py predict --input <parquet>     # Scoring batch con bandas (0.35 / 0.72) y Top-5 motivos SHAP
python main.py monitor --notify-n8n          # PSI + KS + AUC -> POST JSON a Webhook WF-1B de n8n
python main.py pipeline --eda --optimize     # Flujo completo de punta a punta
python main.py serve                         # FastAPI en puerto 8010
```

### Pruebas automatizadas y calidad

```bash
pytest
ruff check src tests main.py
```

## Despliegue en VPS (`169.58.96.176`) sobre la red `izipay_net`

El servicio se integra sin modificar los contenedores existentes (MinIO, Airflow, n8n, Qdrant, Ollama, Caddy):

```bash
# En el VPS
mkdir -p ~/izipay-stack/mlops
cd ~/izipay-stack/mlops

# Copiar el proyecto y configurar credenciales reales en .env
cp .env.example .env
# Editar .env:
#   DATA_SOURCE=minio
#   MINIO_ENDPOINT=http://minio:9000
#   MINIO_ACCESS_KEY=<clave_real>
#   MINIO_SECRET_KEY=<secreto_real>
#   MINIO_BUCKET=programacion-ciencia-datos-g3
#   N8N_WEBHOOK_URL=http://n8n:5678/webhook/airflow-izipay

# Construir imagen y ejecutar entrenamiento inicial (subiendo champion a MinIO)
docker compose build
docker compose run --rm trainer pipeline --eda --upload-minio --notify-n8n

# Levantar API de inferencia en puerto 8010
docker compose up -d api

# Verificar estado
curl http://localhost:8010/health
```

Para orquestar el reentrenamiento diario desde Apache Airflow, consulte [docs/airflow_integration.md](docs/airflow_integration.md).
