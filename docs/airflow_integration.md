# Integración con Apache Airflow (`izipay_medallion_rag_dag`)

Este documento muestra cómo integrar el reentrenamiento, la promoción del modelo *champion* en MinIO, la recarga en caliente de la API FastAPI (`izipay-mlops-api:8010`) y el monitoreo de drift con n8n (`WF-1B`) dentro del DAG productivo existente **`izipay_medallion_rag_dag`** en el VPS (`169.58.96.176`).

## Flujo recomendado en el DAG

```
silver_transform_task (genera silver/transactions_silver.parquet en MinIO)
        │
        ▼
mlops_train_and_register (ejecuta izipay-mlops-trainer sobre izipay_net)
        │
        ▼
mlops_reload_api (POST http://izipay-mlops-api:8010/model/reload)
        │
        ▼
mlops_monitor_and_notify_n8n (PSI + KS + AUC -> POST http://n8n:5678/webhook/airflow-izipay)
```

## Ejemplo de tareas en Airflow

```python
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.providers.http.operators.http import SimpleHttpOperator

with DAG(
    dag_id="izipay_medallion_rag_dag",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["izipay", "medallion", "mlops", "xgboost"],
) as dag:

    # 1. Reentrenamiento completo leyendo desde MinIO Silver y publicando champion en MinIO
    mlops_train_and_register = BashOperator(
        task_id="mlops_train_and_register",
        bash_command=(
            "cd /opt/izipay-stack/mlops && "
            "docker compose run --rm trainer pipeline --eda --upload-minio --notify-n8n"
        ),
    )

    # 2. Recarga en caliente del champion en FastAPI sin reiniciar el contenedor
    mlops_reload_api = SimpleHttpOperator(
        task_id="mlops_reload_api",
        http_conn_id="izipay_mlops_api",  # Host: http://izipay-mlops-api:8010
        endpoint="/model/reload?from_minio=true",
        method="POST",
        headers={"X-API-Key": "{{ var.value.IZIPAY_MLOPS_API_KEY }}"},
        log_response=True,
    )

    mlops_train_and_register >> mlops_reload_api
```

## Consumo directo del modelo desde Airflow o Streamlit

Una vez ejecutado `register --upload-minio`, los artefactos *champion* quedan disponibles en:

- `s3://programacion-ciencia-datos-g3/models/champion/xgb_model.ubj`
- `s3://programacion-ciencia-datos-g3/models/champion/model_bundle.joblib`
- `s3://programacion-ciencia-datos-g3/models/champion/metadata.json`

Y el endpoint de scoring en tiempo real queda disponible en la red `izipay_net`:

```bash
curl -X POST http://izipay-mlops-api:8010/predict \
  -H "Content-Type: application/json" \
  -d '{
    "TransactionID": 990001,
    "TransactionDT": 15800000,
    "TransactionAmt": 420.50,
    "hora_sin": 0.25,
    "hora_cos": 0.96,
    "ProductCD": "C",
    "card1": 9500,
    "card4": "visa",
    "card6": "credit",
    "C1": 6,
    "C2": 5,
    "D1": 2.0
  }'
```
