# izipay-mlops: prompt, arquitectura y algoritmo

Detección de fraude en medios de pago para **Izipay** con aprendizaje supervisado
(**XGBoost Classifier**) y prácticas MLOps de extremo a extremo, integrado al ecosistema
productivo en VPS (MinIO, Apache Airflow, n8n, Qdrant, Google Sheets y Copiloto RAG en Telegram).

| Atributo | Especificación |
|---|---|
| Proyecto | `izipay-mlops` (`TRAINING_IZIPAY_XGBOOST`) |
| Programa | Proyecto de Maestría · Ingeniería de Datos & MLOps · 2026 |
| Algoritmo | **XGBoost Classifier** (`xgboost.XGBClassifier`, *gradient boosting* sobre árboles de decisión) |
| Tipo de aprendizaje | Supervisado · clasificación binaria altamente desbalanceada ($3.50\%$ fraude / $96.50\%$ legítima) |
| Fuente | MinIO · `programacion-ciencia-datos-g3/silver/transactions_silver.parquet` (28.0 MiB, ~590,540 tx) + soporte opcional a tablas `train_*_transformed.parquet` |
| Despliegue | Docker Compose en VPS Ubuntu (`169.58.96.176`, 8 vCPUs, 23 GiB RAM, Swap 4 GiB, sin GPU) integrado a la red Docker existente `izipay_net` |
| Gobernanza | D.S. N° 115-2025-PCM (Ley N° 31814 - Riesgo Alto), Ley N° 29733, EU AI Act (Art. 50), NTP-ISO/IEC 42001:2025, OFIS-GML-P07 |

---

## 1. Algoritmo de aprendizaje supervisado

### 1.1 Qué se usa

**XGBoost Classifier** (`xgboost.XGBClassifier`): un *ensemble* de árboles de decisión
entrenados secuencialmente mediante *gradient boosting*, donde cada árbol corrige los
errores residuales (gradiente de la pérdida logística) de los árboles anteriores.

Es **aprendizaje supervisado** porque el modelo aprende a partir de transacciones históricas
etiquetadas: para cada operación, el vector de características $X$ (monto transformado,
ciclicidad horaria, variables de conteo `C*`, deltas temporales `D*`, tarjeta y producto)
se empareja con la etiqueta real observada $y \in \{0, 1\}$ (`isFraud`).

Es **clasificación binaria probabilística** porque el modelo estima la probabilidad de fraude
$\hat{p} = P(y = 1 \mid X) \in [0, 1]$, la cual se traduce en acciones operativas mediante
umbrales de decisión de negocio.

### 1.2 Formulación del problema y reglas de negocio (Izipay)

- **Unidad de predicción**: una transacción individual (`TransactionID`).
- **Variable objetivo ($y$)**: `isFraud` (`0` = legítima, `1` = fraude; tasa base $\approx 3.50\%$).
- **Predictores ($X$)**: variables limpias y transformadas disponibles en el instante de la
  autorización (sin fuga de información futura; nunca usar `TransactionID` ni `isFraud` como features).
- **Política de umbrales operativos (3 bandas de decisión)**:
  - $\hat{p} < 0.35$: **Fast-Track** (aprobación automática sin fricción).
  - $0.35 \le \hat{p} < 0.72$: **Mitigación sin rechazo** (desafío adaptativo **2FA/OTP**, obligatorio especialmente en tickets $> \$200$).
  - $\hat{p} \ge 0.72$: **Rechazo preventivo + Alerta SOC** (bloqueo con motivos explicables **SHAP**).

### 1.3 Variables predictoras (Capa Silver en MinIO)

La fuente principal es `programacion-ciencia-datos-g3/silver/transactions_silver.parquet`
(generado automáticamente por el DAG `izipay_medallion_rag_dag` en Apache Airflow):

| Grupo | Variables disponibles en Silver |
|---|---|
| Identificación y orden temporal | `TransactionID` (ID, excluida de $X$), `TransactionDT` (orden temporal para split) |
| Objetivo | `isFraud` (binaria `0`/`1`) |
| Monto y escala | `TransactionAmt`, `log_TransactionAmt`, `amt_scaled` |
| Estacionalidad horaria | `hora_sin`, `hora_cos` |
| Perfil de tarjeta y producto | `ProductCD`, `card1`, `card2`, `card4`, `card6`, `addr1` + columnas One-Hot (`prod_*`, `card6_*`) |
| Conteos transaccionales | `C1`, `C2`, `C4`, `C5`, `C6`, `C7`, `C8`, `C9`, `C10`, `C11`, `C12`, `C13`, `C14` |
| Deltas temporales | `D1`, `D2`, `D3`, `D4`, `D10`, `D15` |

### 1.4 Entrenamiento, desbalanceo y validación

| Aspecto | Decisión técnica |
|---|---|
| Función de pérdida | `binary:logistic` |
| Manejo de desbalanceo | `scale_pos_weight` calculado dinámicamente como $N_{\text{neg}} / N_{\text{pos}} \approx 27.6$ |
| Hiperparámetros base | `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=5`, `n_estimators=1000`, `tree_method=hist`, `eval_metric=aucpr` |
| Partición de datos | **Estrictamente temporal** ordenada por `TransactionDT`: Train ($70\%$) $\rightarrow$ Validación ($15\%$) $\rightarrow$ Test holdout ($15\%$). **Nunca aleatoria** para evitar fuga temporal. |
| Early stopping | 50 rondas sobre el conjunto de validación (`aucpr` / `auc`) |
| Optimización | Optuna (`TPESampler` + `MedianPruner`) con validación temporal expansiva (*TimeSeriesSplit*) |
| Producción | Tras evaluar en Test holdout, se reentrena el modelo *champion* usando los mejores hiperparámetros y la iteración óptima |
| Métricas principales | **AUC-ROC** (umbral de gobernanza $\ge 0.85$), **PR-AUC (Average Precision)**, **Recall en fraude**, **F1-Score**, **Error de Inclusión (FPR)** y matriz de confusión por banda operativa |
| Explicabilidad | **SHAP** (`TreeExplainer`) para importancia global y top-5 motivos por transacción bloqueada |
| Baselines de referencia | Clasificador Dummy estratificado y Regresión Logística balanceada (`class_weight="balanced"`) |

### 1.5 Por qué XGBoost Classifier

- Rendimiento estado del arte en datos tabulares financieros con relaciones no lineales complejas (monto $\times$ hora $\times$ frecuencia `C*` $\times$ delta `D*`).
- Manejo nativo de desbalanceo extremo mediante `scale_pos_weight` y soporte de `tree_method="hist"` eficiente en CPU (ideal para el VPS de 8 vCPUs sin GPU).
- Persistencia ligera y portable en formato nativo **UBJSON** (`.ubj`) + bundle **Joblib** (`.joblib`).
- Explicabilidad exacta y rápida con `shap.TreeExplainer`, requisito crítico para auditoría regulatoria (D.S. N° 115-2025-PCM y OFIS-GML-P07).
- La arquitectura aplica el **patrón Strategy**, permitiendo incorporar en el futuro otros algoritmos (p. ej. LightGBM, Random Forest o ensamble híbrido con Isolation Forest) desde `config/config.yaml` sin reescribir el pipeline.

---

## 2. Arquitectura

### 2.1 Decisión arquitectónica (ADR-001)

**Monolito modular en Python**, no microservicios. Un único paquete instalable
(`src/izipay_mlops`) con separación estricta de responsabilidades. **MinIO, Apache Airflow,
n8n, Qdrant, Ollama, Caddy y Google Sheets** son servicios ya operativos en el VPS sobre
la red Docker `izipay_net`, por lo que `izipay-mlops` se integra con ellos mediante
adaptadores limpios sin duplicar infraestructura.

### 2.2 Vista lógica

```mermaid
flowchart LR
    subgraph MINIO["MinIO · programacion-ciencia-datos-g3"]
        S["silver/transactions_silver.parquet<br/>~590,540 tx · 28.0 MiB"]
        GM["models/champion/<br/>model.ubj + bundle.joblib"]
        GA["gold/audit_logs/<br/>eval + drift JSON"]
    end

    subgraph APP["izipay-mlops (monolito modular Python)"]
        direction TB
        D["data/<br/>ingesta · validación · preprocesamiento · EDA"]
        F["features/<br/>selección · ratios · encoding sin fuga"]
        T["training/<br/>split temporal · XGBoost · Optuna · SHAP · métricas"]
        P["persistence/<br/>Joblib + UBJSON · champion/challenger"]
        I["inference/<br/>scoring + bandas 0.35 / 0.72 + motivos SHAP"]
        M["monitoring/<br/>drift PSI/KS · degradación AUC · alerta n8n"]
        A["api/<br/>FastAPI /predict · /health · /model/info"]
        D --> F --> T --> P --> I --> A
        P --> M
    end

    S -->|"lectura Parquet<br/>MinIO/local"| D
    P -->|"publica artefactos"| GM
    M -->|"auditoría + webhook"| GA
    M -->|"POST JSON"| N8N["n8n WF-1B<br/>Sheets + Telegram + Qdrant RAG"]
    AF["Apache Airflow<br/>izipay_medallion_rag_dag"] -.->|"orquesta CLI / API"| APP
    A --> U["SOC / Streamlit / Integraciones"]
```

### 2.3 Flujo de datos y ciclo de vida

```
MinIO Silver (programacion-ciencia-datos-g3/silver/transactions_silver.parquet)
  │ ingest      Descarga/lee Parquet desde MinIO (o local) con caché controlado  datasets/raw/
  ▼
  │ validate    Reglas de calidad: esquema, 0 nulos críticos, rango isFraud,
  │             monotonía TransactionDT, tasa de fraude esperada                 reports/validation/
  │ eda         Resumen JSON, reporte Markdown y gráficos PNG de fraude          reports/eda/
  │ preprocess  Limpieza defensiva, tipado categórico/numérico, eliminación IDs  datasets/interim/
  ▼
  │ features    Features sin fuga ajustadas SOLO sobre Train (ratios de monto,
  │             interacciones, codificación persistible en el bundle)            datasets/processed/
  ▼
  │ optimize    Optuna (TPE + MedianPruner) con validación temporal expansiva    experiments/optuna/
  │ train       Split temporal (70/15/15) -> XGBClassifier (scale_pos_weight) ->
  │             early stopping -> evaluación holdout -> bundle Joblib + UBJSON   models/
  │ evaluate    AUC-ROC, PR-AUC, F1, Recall, FPR, matriz de confusión, curvas
  │             ROC/PR, calibración, análisis de umbrales (0.35 / 0.72) y SHAP   reports/evaluation/
  │ register    Registro local champion/challenger + publicación en MinIO
  ▼             (promueve solo si mejora AUC-ROC y cumple AUC >= 0.85)           models/registry/
  │ predict     Scoring batch/online con banda operativa y Top-5 motivos SHAP    reports/predictions/ · API
  │ monitor     Drift (PSI + KS) y degradación AUC -> POST a Webhook n8n WF-1B   reports/monitoring/
```

### 2.4 Estructura del proyecto (`TRAINING_IZIPAY_XGBOOST`)

```
TRAINING_IZIPAY_XGBOOST/
├── config/
│   ├── config.yaml              Comportamiento (MinIO, columnas, split, umbrales 0.35/0.72, monitoreo)
│   └── hyperparameters.yaml     Hiperparámetros base y espacio de búsqueda Optuna para XGBoost
├── src/izipay_mlops/
│   ├── settings.py              Configuración tipada (Pydantic) YAML + .env
│   ├── cli.py                   CLI única con Typer (main.py)
│   ├── exceptions.py · logging_config.py
│   ├── data/                    minio_client · ingestion · validation · preprocessing · eda · synthetic
│   ├── features/                feature_engineering
│   ├── training/                split · trainer (Strategy + Factory) · evaluator · explainability · optimization
│   ├── persistence/             joblib_manager · model_registry · minio_model_store
│   ├── inference/               predictor
│   ├── monitoring/              data_drift · model_performance · webhook_notifier
│   ├── pipelines/               steps · training_pipeline · inference_pipeline
│   └── api/                     main · schemas
├── tests/                       Unitarias + extremo a extremo con datos sintéticos (pytest)
├── notebooks/                   Experimentación y análisis SHAP (reutiliza src/izipay_mlops)
├── datasets/ models/ experiments/ reports/ logs/
├── main.py · pyproject.toml · Dockerfile · docker-compose.yml · .env.example · .gitignore
└── docs/PROMPT_Y_ARQUITECTURA_IZIPAY.md
```

### 2.5 Patrones de diseño

| Patrón | Aplicación en `izipay-mlops` |
|---|---|
| Pipeline | `Pipeline` y `PipelineStep`: etapas encadenables o ejecutables de forma independiente |
| Strategy | `ModelStrategy` $\rightarrow$ `XGBoostClassifierStrategy` (extensible a LightGBM / RandomForest sin cambiar el pipeline) |
| Factory | `ModelFactory` (modelos) y `build_repository` (fuente MinIO vs. local) |
| Repository | `MinioParquetRepository` y `LocalParquetRepository` tras una interfaz común |
| Adapter | `MinioStorage` (boto3/minio), `MinioModelStore` (artefactos serializados) y `N8nWebhookNotifier` |
| Dependency Injection | Cada etapa recibe un `PipelineContext` (config, settings, logger, artefactos) |
| Configuration | `config.yaml` + `hyperparameters.yaml` versionados; credenciales exclusivamente en `.env` |

### 2.6 Vista de despliegue en VPS (`169.58.96.176`)

```mermaid
flowchart TB
    subgraph HOST["VPS Linux Ubuntu · 169.58.96.176 · 8 vCPUs · 23 GiB RAM"]
        subgraph NET["Red Docker existente: izipay_net"]
            MINIO["minio (:9000 / :9001)<br/>Bucket programacion-ciencia-datos-g3"]
            AF["airflow-webserver (:8080)<br/>airflow-scheduler<br/>izipay_medallion_rag_dag"]
            N8N["n8n (:5678)<br/>WF-1A · WF-1B · WF-2"]
            QDR["qdrant (:6333)<br/>3D PCA + RAG 768d"]
            OLL["ollama (:11434)<br/>nomic-embed-text"]
            CAD["caddy (:80 / :443)<br/>izipay-n8n.duckdns.org"]
            subgraph NEW["Nuevo stack: ~/izipay-stack/mlops"]
                API["izipay-mlops-api<br/>FastAPI · :8010"]
                TR["izipay-mlops-trainer (job)<br/>python main.py pipeline"]
            end
        end
        VOL[("datasets · models · reports<br/>experiments · logs")]
    end

    TR -->|http://minio:9000| MINIO
    TR -->|POST /webhook/airflow-izipay| N8N
    API --- VOL
    TR --- VOL
    API -->|carga champion opcional| MINIO
    AF -.->|dispara job / consume modelo| TR
    N8N -->|alerta + auditoría| EXT["Telegram SOC + Google Sheets"]
    N8N -->|RAG| QDR
```

- **Integración limpia con `izipay_net`**: El `docker-compose.yml` de `izipay-mlops` declara `networks: izipay_net: external: true` para conectarse directamente a `http://minio:9000` y `http://n8n:5678/webhook/airflow-izipay` sin tocar los contenedores productivos actuales.
- **Puertos sin conflicto**: `80/443` (Caddy), `5678` (n8n), `6333` (Qdrant), `8080` (Airflow), `9000/9001` (MinIO), `11434` (Ollama). La API de inferencia de `izipay-mlops` utiliza el puerto **`8010`** (`API_PORT` en `.env`).
- **Desarrollo local en Windows (`C:\Users\Ideas\Desktop\TRAINING_IZIPAY_XGBOOST`)**: soporta conexión remota a MinIO del VPS (`MINIO_ENDPOINT=http://169.58.96.176:9000`) o modo offline con datos sintéticos (`python main.py seed`) para pruebas rápidas antes de desplegar al VPS.

### 2.7 Comandos CLI esperados

```bash
# Desarrollo local y pipeline paso a paso
python main.py seed                          # Genera Parquet sintético con esquema Silver Izipay
python main.py ingest                        # Lee silver/transactions_silver.parquet desde MinIO o local
python main.py validate                      # Valida calidad y genera reporte JSON
python main.py eda                           # Genera resumen JSON, reporte MD y gráficos PNG
python main.py preprocess                    # Limpieza defensiva y tipado
python main.py features                      # Ingeniería de características sin fuga
python main.py optimize --n-trials 30        # Optimización Optuna temporal
python main.py train                         # Entrenamiento XGBClassifier + Joblib + UBJSON
python main.py evaluate                      # Métricas, curvas ROC/PR, umbrales y SHAP
python main.py register                      # Registro champion/challenger local + subida a MinIO
python main.py predict --input <parquet>     # Scoring batch con bandas (0.35 / 0.72) y motivos SHAP
python main.py monitor --notify-n8n          # PSI + KS + AUC -> POST a Webhook WF-1B de n8n
python main.py pipeline --eda --optimize     # Flujo completo de punta a punta
python main.py serve                         # Levanta FastAPI en puerto 8010

# Despliegue en VPS (dentro de ~/izipay-stack/mlops conectado a izipay_net)
docker compose build
docker compose run --rm trainer pipeline --eda
docker compose up -d api
```

---

## 3. Prompt para construir el proyecto en Antigravity

Copia y pega el siguiente bloque completo en **Antigravity** dentro de la carpeta
`C:\Users\Ideas\Desktop\TRAINING_IZIPAY_XGBOOST`:

````markdown
# Rol
Actúa como ingeniero de MLOps senior especializado en detección de fraude financiero.
Construye un proyecto Python completo, modular y listo para producción en la carpeta actual
(`TRAINING_IZIPAY_XGBOOST`), aplicando mejores prácticas de ingeniería de software,
reproducibilidad, pruebas automatizadas y gobernanza de IA.

# Objetivo
Proyecto `izipay-mlops`: sistema de entrenamiento, evaluación, serialización, servicio API
y monitoreo MLOps para detección de fraude en medios de pago de **Izipay** con aprendizaje
supervisado (**XGBoost Classifier**), leyendo desde la capa Silver de un Data Lake en MinIO
e integrándose con el stack productivo existente en VPS (`izipay_net`: MinIO, Apache Airflow
y Webhook `WF-1B` de n8n).

# Datos de entrada (Capa Silver en MinIO)
- Servidor MinIO existente: bucket `programacion-ciencia-datos-g3`, prefijo `silver/`.
- Archivo principal: `silver/transactions_silver.parquet` (~28.0 MiB, ~590,540 filas,
  ~3.50% clase positiva `isFraud == 1`).
- Esquema esperado en `transactions_silver.parquet`:
  - Identificación y tiempo: `TransactionID` (int, excluir de features), `TransactionDT` (orden temporal).
  - Target binario: `isFraud` (`0` legítima, `1` fraude).
  - Monto y estacionalidad: `TransactionAmt`, `log_TransactionAmt`, `amt_scaled`, `hora_sin`, `hora_cos`.
  - Categóricas / tarjeta: `ProductCD`, `card1`, `card2`, `card4`, `card6`, `addr1`, más
    posibles columnas One-Hot (`prod_*`, `card6_*`).
  - Conteos y deltas: `C1`, `C2`, `C4`, `C5`, `C6`, `C7`, `C8`, `C9`, `C10`, `C11`, `C12`, `C13`, `C14`,
    `D1`, `D2`, `D3`, `D4`, `D10`, `D15`.
- Nota importante: el código debe tolerar columnas adicionales o faltantes opcionales
  (por ejemplo si se apunta a `train_transaction_transformed.parquet` en `config.yaml`) y
  garantizar que no haya fuga de datos (`TransactionID` e `isFraud` nunca entran en `X`).

# Requisitos funcionales
1. **Ingesta intercambiable (Repository Pattern)**: leer `transactions_silver.parquet` desde
   MinIO (usando `boto3` o `minio`) o desde ruta local (`data_source: minio | local` en
   `config.yaml`), guardando copia de trabajo en `datasets/raw/`.
2. **Validación de calidad**: generar reporte JSON en `reports/validation/` verificando
   columnas obligatorias, tipos, ausencia de nulos en `isFraud` y `TransactionDT`, rango
   válido de `isFraud` ({0, 1}), duplicados por `TransactionID`, tasa de fraude y cobertura temporal.
3. **EDA reproducible**: generar `reports/eda/eda_summary.json`, reporte Markdown y gráficos
   PNG (distribución de `isFraud`, distribución de `log_TransactionAmt` por clase, tasa de
   fraude por `ProductCD`, `card4` y hora del día).
4. **Preprocesamiento defensivo**: imputación segura para columnas numéricas/categóricas que
   puedan llegar con nulos en inferencia, codificación consistente (categorías o OHE) ajustada
   únicamente sobre Train y serializada dentro del artefacto del modelo.
5. **Ingeniería de características sin fuga**: crear features derivadas determinísticas
   (ej. `amt_to_card1_mean_ratio` calculada solo con estadísticas de Train, indicador
   `is_high_ticket_200` para regla de negocio > $200, interacción monto-hora) manteniendo
   compatibilidad con inferencia unitaria vía API.
6. **Modelo supervisado XGBoost Classifier (solo XGBoost por ahora)**:
   - Implementar bajo el patrón Strategy (`ModelStrategy` -> `XGBoostClassifierStrategy`) y
     `ModelFactory` para extensibilidad futura.
   - Partición estrictamente temporal ordenada por `TransactionDT`: Train (70%) -> Validación
     (15%) -> Test holdout (15%). NUNCA split aleatorio.
   - Manejo de desbalanceo calculando `scale_pos_weight = count(y==0) / count(y==1)` sobre Train.
   - `tree_method="hist"`, `objective="binary:logistic"`, `eval_metric="aucpr"`, early stopping
     de 50 rondas sobre Validación.
7. **Optimización con Optuna**: búsqueda de hiperparámetros (`max_depth`, `learning_rate`,
   `subsample`, `colsample_bytree`, `min_child_weight`, `reg_alpha`, `reg_lambda`) con
   `TPESampler`, `MedianPruner` y `TimeSeriesSplit` maximizando `PR-AUC` / `AUC-ROC`.
8. **Evaluación integral y explicabilidad SHAP**:
   - Métricas en Test holdout: `AUC-ROC`, `PR-AUC`, `F1-Score`, `Precision`, `Recall`,
     `FPR` (Error de Inclusión), `Brier Score` y comparación contra 2 baselines
     (DummyClassifier y LogisticRegression balanceada).
   - Evaluación por bandas operativas de Izipay:
     - `prob < 0.35`: `FAST_TRACK`
     - `0.35 <= prob < 0.72`: `MITIGACION_2FA_OTP`
     - `prob >= 0.72`: `RECHAZO_PREVENTIVO_SOC`
   - Gráficos PNG en `reports/evaluation/`: curva ROC, curva Precision-Recall, matriz de
     confusión, importancia de variables y summary plot de **SHAP** (`TreeExplainer`).
9. **Serialización y registro Champion/Challenger (local + MinIO)**:
   - Guardar el modelo entrenado en DOS formatos:
     1) **UBJSON nativo** (`models/<version>/xgb_model.ubj`) para máxima portabilidad.
     2) **Bundle Joblib** (`models/<version>/model_bundle.joblib`) que incluya preprocesador,
        lista ordenada de features, umbrales operativos (0.35 / 0.72), versión y métricas.
   - Registro `models/registry/registry.json` con lógica champion/challenger: promover a
     `champion` solo si `auc_roc >= 0.85` y supera (o iguala sin champion previo) el `auc_roc`
     del champion actual.
   - Adaptador `MinioModelStore` que suba el artefacto champion a MinIO en
     `programacion-ciencia-datos-g3/models/champion/` (`xgb_model.ubj`, `model_bundle.joblib`,
     `metadata.json`) para que Apache Airflow y FastAPI puedan consumirlo directamente.
10. **Inferencia y API FastAPI**:
    - Predictor batch y en tiempo real que devuelve `fraud_probability`, `decision_band`
      (`FAST_TRACK` / `MITIGACION_2FA_OTP` / `RECHAZO_PREVENTIVO_SOC`), `requires_2fa_otp`
      (bool) y `top_shap_reasons` (Top-5 variables que más contribuyeron al score).
    - Endpoints FastAPI en puerto `8010`:
      - `GET /health`
      - `GET /model/info` (versión champion, métricas, fecha de entrenamiento, umbrales)
      - `POST /predict` (predicción unitaria y batch con validación Pydantic; nunca loguear PAN/PII)
      - `POST /model/reload` (recarga el modelo champion desde disco o MinIO)
    - Soporte opcional de `X-API-Key` configurable por `.env`.
11. **Monitoreo de drift e integración con VPS (`n8n WF-1B` y Airflow)**:
    - Calcular PSI (Population Stability Index) y test Kolmogorov-Smirnov (KS) sobre
      `log_TransactionAmt` y features clave, más evaluación de degradación (`AUC-ROC < 0.85`).
    - Determinar `alerta_critica = (psi > 0.25) or (auc_roc < 0.85) or (tasa_fraude > 0.05)`.
    - Guardar log JSON en `reports/monitoring/` y opcionalmente subirlo a MinIO en
      `gold/audit_logs/`.
    - Enviar POST JSON al webhook productivo de n8n (`N8N_WEBHOOK_URL`, por defecto
      `http://n8n:5678/webhook/airflow-izipay`) con el contrato exacto que espera `WF-1B`:
      ```json
      {
        "timestamp_utc": "ISO-8601",
        "dag_id": "izipay_mlops_xgboost",
        "run_id": "...",
        "psi": 0.0,
        "auc_roc": 0.0,
        "tasa_fraude": 0.0,
        "alerta_critica": false
      }
      ```
12. **Generador de datos sintéticos (`seed`)**: comando `python main.py seed` que genere un
    Parquet sintético realista (~10,000 filas, ~3.5% fraude) con el esquema exacto de
    `transactions_silver.parquet` para ejecutar pruebas unitarias y E2E sin requerir MinIO.

# Arquitectura y estándares de código
- Monolito modular con `src/` layout instalable vía `pyproject.toml`:
  `src/izipay_mlops/{data,features,training,persistence,inference,monitoring,pipelines,api}/`.
- Patrones: Pipeline, Strategy, Factory, Repository, Adapter, Dependency Injection, Configuration.
- Configuración tipada con `pydantic-settings`: comportamiento en `config/config.yaml` y
  `config/hyperparameters.yaml`; secretos exclusivamente en `.env` (incluir `.env.example`
  sin claves reales).
- CLI única en `main.py` usando `Typer` (`seed`, `ingest`, `validate`, `eda`, `preprocess`,
  `features`, `optimize`, `train`, `evaluate`, `register`, `predict`, `monitor`, `pipeline`,
  `serve`).
- Calidad: type hints completos, `ruff`, `pytest` (pruebas unitarias + prueba E2E completa
  sobre datos sintéticos que verifique entrenamiento, serialización `.ubj`/`.joblib`,
  inferencia FastAPI y payload de monitoreo).
- Logging estructurado (consola + archivo rotativo en `logs/`) y excepciones de dominio propias.

# Infraestructura y despliegue en VPS
- `Dockerfile` multi-stage con Python 3.11, usuario no root y `HEALTHCHECK` contra `/health`.
- `docker-compose.yml` diseñado para desplegarse en el VPS (`~/izipay-stack/mlops`)
  conectado a la red Docker externa ya existente **`izipay_net`**:
  - Servicios: `api` (puerto `8010:8010`, `restart: always`) y `trainer` (perfil `jobs` para
    ejecutar `docker compose run --rm trainer pipeline --eda`).
  - Volúmenes montados para `datasets/`, `models/`, `reports/`, `experiments/` y `logs/`.
  - Variables internas por defecto para VPS: `MINIO_ENDPOINT=http://minio:9000`,
    `MINIO_BUCKET=programacion-ciencia-datos-g3`, `N8N_WEBHOOK_URL=http://n8n:5678/webhook/airflow-izipay`.
- Incluir también un ejemplo de integración en `docs/airflow_integration.md` mostrando cómo
  invocar el reentrenamiento/scoring desde el DAG existente `izipay_medallion_rag_dag`.

# Entregables y verificación obligatoria
1. Código fuente completo, limpio y documentado.
2. Ejecutar `python main.py seed` y correr `pytest` completo asegurando que todas las pruebas pasen.
3. Ejecutar una corrida real E2E sobre el dataset sintético (`python main.py pipeline --eda`)
   verificando que se generen los artefactos `xgb_model.ubj`, `model_bundle.joblib`, reportes
   de evaluación/SHAP y que `/health` y `/predict` respondan correctamente.
4. `README.md` claro en español con arquitectura, metodología, comandos locales y pasos exactos
   para desplegar en el VPS sobre `izipay_net`.
````