# INTER-TEAM TECHNICAL AGREEMENT

## PROJECT: Adaptive Machine Learning Model Updating

---

## General Information

**Objective:** Establish consistent data, model, deployment, and monitoring interfaces so that the three teams can develop in parallel without depending on one another's completion.

---

## PART 1. DATA PIPELINE → AI → MLOPS

### 1. Data Contract – Feature Table

*Responsible team: Data Pipeline | Reviewing teams: AI, MLOps*

#### 1.1. Data Source Information

| Item                       | Agreed Information                                                                                                                                                                                                                                                             |
| :------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Datasets**         | 1. **Historical Benchmark:** Beijing Multi-Site Air Quality Dataset and Elec2 Dataset2. **Live / Vietnam Air Quality:** OpenAQ (PM2.5) + Open-Meteo ERA5 (Weather)                                                                                                 |
| **Data sources**     | - Beijing Air Quality: Kaggle (`sid321axn/beijing-multisite-airquality-data-set`), UCI (`10.24432/C5RK5G`)- Elec2: River ML datasets (`river.datasets.Elec2`)- Vietnam PM2.5: OpenAQ API- Vietnam Weather: Open-Meteo API (Historical / Forecast Weather model `era5`) |
| **Cities / regions** | - Beijing: 12 monitoring stations in Beijing- Vietnam: Hanoi and Ho Chi Minh City (HCMC)- Elec2: New South Wales, Australia                                                                                                                                                    |
| **Data time range**  | - Beijing: 2013-03-01 – 2017-02-28 (hourly)- Vietnam: 2024-11-14 – 2026-11-14 (2 years, according to `vietnam_pipeline.toml`); one-week sample: 2025-11-15 – 2025-11-22                                                                                                   |
| **Data formats**     | Parquet (primary processing/storage format) / CSV (sample or exported data)                                                                                                                                                                                                    |
| **Storage location** | MinIO S3 object storage (buckets: `raw`, `staging`, `features`) at `http://minio:9000` (inside Docker) or `http://localhost:9000` (host); local storage at `data/raw/` and `data/sample/`                                                                        |
| **Update frequency** | Hourly                                                                                                                                                                                                                                                                         |
| **Owner**            | Data Pipeline Team (`@ngynqt`, `@HuynhThiCamGiang`, `@XuanHuong63`)                                                                                                                                                                                                      |

#### 1.2. Feature Table Schema

- **Table name:** `pm25_hourly_features`
- **Description:** An hourly feature table containing historical PM2.5 concentrations, lag features, rolling mean features, meteorological variables (including rainfall/precipitation), and time-based features for PM2.5 forecasting.
- **Base Observation Schema (8 columns produced by `ingest/feature_contract.py` & stored in `s3://raw/` / `data/sample/`):** `station_id`, `event_time`, `pm25_ug_m3`, `temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`.

| No. | Column name               | Data type                |  Unit  | Nullable? | Description                                         |
| :-: | ------------------------- | ------------------------ | :-----: | --------- | --------------------------------------------------- |
|  1  | `station_id`            | STRING                   |    -    | No        | Monitoring station identifier                       |
|  2  | `event_time`            | TIMESTAMP (ISO 8601 UTC) |   UTC   | No        | Observation time, rounded to the hour               |
|  3  | `pm25_ug_m3`            | FLOAT                    | µg/m³ | Yes       | Measured PM2.5 concentration at the current time    |
|  4  | `pm25_lag_1h`           | FLOAT                    | µg/m³ | Yes       | PM2.5 concentration lagged by 1 hour                |
|  5  | `pm25_lag_3h`           | FLOAT                    | µg/m³ | Yes       | PM2.5 concentration lagged by 3 hours               |
|  6  | `pm25_lag_24h`          | FLOAT                    | µg/m³ | Yes       | PM2.5 concentration lagged by 24 hours              |
|  7  | `pm25_rolling_mean_3h`  | FLOAT                    | µg/m³ | Yes       | Mean PM2.5 concentration over the previous 3 hours  |
|  8  | `pm25_rolling_mean_24h` | FLOAT                    | µg/m³ | Yes       | Mean PM2.5 concentration over the previous 24 hours |
|  9  | `temperature_c`         | FLOAT                    |   °C   | Yes       | Air temperature                                     |
| 10 | `relative_humidity_pct` | FLOAT                    |    %    | Yes       | Relative humidity                                   |
| 11 | `wind_speed_m_s`        | FLOAT                    |   m/s   | Yes       | Wind speed                                          |
| 12 | `wind_direction_deg`    | FLOAT                    | Degree | Yes       | Wind direction                                      |
| 13 | `precipitation_mm`      | FLOAT                    |   mm   | Yes       | Hourly precipitation / rainfall                     |
| 14 | `hour`                  | INTEGER                  |  0–23  | No        | Hour of day                                         |
| 15 | `weekday`               | INTEGER                  |  0–6  | No        | Day of the week                                     |
**Notes:**

- Lag and rolling mean features must be calculated separately for each monitoring station (`station_id`).
- Lag features represent historical observations and must not use future data.
- Rolling mean features must be calculated using historical data only to avoid data leakage.
- `hour` is extracted from `event_time`.
- `weekday` is extracted from `event_time`, where 0 represents Monday and 6 represents Sunday.
- Missing historical values may result in NULL values in lag and rolling mean features.
- For the Vietnam dbt feature mart (`dbt_pm25`), additional calendar/location columns (`city` STRING, `is_weekend` BOOLEAN, `is_holiday` BOOLEAN) may be included alongside the 15 core columns above.

#### 1.3. Data Rules

| Topic                                | Agreed Approach                                                                                                                                                                                                                                                                                                    |
| :----------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Timestamp format**           | ISO 8601 (`YYYY-MM-DDTHH:MM:SSZ`)                                                                                                                                                                                                                                                                                |
| **Timezone**                   | UTC (timezone-aware timestamps are mandatory; local timestamps from source systems must be normalized to UTC)                                                                                                                                                                                                      |
| **Missing values**             | Preserve `NaN` for numeric fields. Do not impute or silently drop missing values in the schema adapter layer.                                                                                                                                                                                                    |
| **Duplicate records**          | Identify records using the composite key `(station_id, event_time)`. Duplicate records are not allowed; raise an error if detected.                                                                                                                                                                              |
| **Outliers**                   | Reject non-finite values (`inf`, `-inf`) and physically invalid ranges (e.g., `pm25_ug_m3 < 0`, `relative_humidity_pct` outside `[0, 100]`, `wind_speed_m_s < 0`, `wind_direction_deg` outside `[0, 360]`, `precipitation_mm < 0`); preserve valid extreme pollution spikes for drift detection. |
| **Late-arriving data**         | Retain late-arriving records; do not silently discard them. Associate them with the corresponding station and `target_time`. The model should calculate errors only when the actual label becomes available.                                                                                                     |
| **Data updates / corrections** | Idempotent ingestion keyed by `(station_id, event_time)`. MinIO Parquet uploads skip existing objects by default and overwrite only when explicitly run with `--force` (updating `manifest.json`).                                                                                                           |
| **Data validation**            | Validate schema, data types, primary keys, and hourly timestamp alignment through `ingest/feature_contract.py`; check data completeness and gaps using `verify_vietnam_data.py`.                                                                                                                               |

**Incoming observation batches.** Call `ingest.sources.load_observations(source, config,
start_utc=..., end_utc=...)` before passing source observations to processing.
One batch is all selected station rows in one call, after the source join and
optional half-open UTC window. The missing rate is the total number of missing
cells across the six numeric base columns divided by `6 × row count`. Exactly
10% passes this check, and each numeric column must also have at most 50%
missing rows. Above 10% overall, above 50% in any single numeric column, an empty
batch, invalid keys, schema or physical values block admission. The caller receives an exception and the
`ingest.sources` logger emits an ERROR named `data_quality_alert` to the
application log (stderr by default). Historical per-station completeness
measures valid hours against the expected timeline. Engineered features and
their warm-up nulls are evaluated downstream.
See [How to add a new data source](ingest_setup.md#how-to-add-a-new-data-source).

#### 1.4. Handoff Between Teams

- **Data Pipeline provides data at:** MinIO bucket `features` (`s3://features/`) or `data/sample/` (`openaq_pm25_hanoi_hcmc.csv`, `openmeteo_weather_hanoi_hcmc.csv`, `beijing_multisite_features.csv`); Beijing Parquet data at `s3://raw/beijing_pm25/`.
- **AI reads data using:** Pandas / PyArrow (`pd.read_parquet()`, `pd.read_csv()`).
- **MLOps accesses data using:** MinIO S3 API via Boto3 or a mounted shared volume.
- **Update frequency:** Hourly.
- **Confirmation:** Data Pipeline: Nguyễn Quốc Tường (`@ngynqt` – Confirmed) | AI: Pending - Sprint 2 | MLOps: Nguyệt

---

## PART 2. AI → MLOPS

### 2. Model Interface Contract

*Responsible team: AI | Reviewing team: MLOps*

#### 2.1. Model Information

| Item                         | Agreed Approach                                                                                                                                                                                                                                                                                                             |
| :--------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Problem type**       | PM2.5 Forecasting                                                                                                                                                                                                                                                                                                           |
| **Model algorithm**    | - Primary experiment: LightGBM Regressor (`LGBMRegressor`)- Baseline for comparison: Persistence model (uses the current PM2.5 value as the forecast for the future)                                                    |
| **Framework**          | LightGBM / Scikit-Learn                                                                                                                                                                                                                                                                                                     |
| **Language / version** | Python 3.11                                                                                                                                                                                                                                                                                                                 |
| **Input features**     | Standardized 13-feature schema (`pm25-13-v2-int64-calendar`): `station_id`, `pm25_ug_m3`, three PM2.5 lag features (`pm25_lag_1h`, `pm25_lag_3h`, `pm25_lag_24h`), three time-based features (`hour`, `weekday`, `month`), and five weather features (`temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`). |
| **Prediction target**  | `predicted_pm25_ug_m3` (PM2.5 concentration at the forecast time)                                                                                                                                                                                                                                                         |
| **Forecast horizon**   | 1 hour (1-hour-ahead forecast: `target_time = event_time + 1h`)                                                                                                                                                                                                                                                           |
| **Output type**        | FLOAT (non-negative real number: `np.maximum(prediction, 0)`)                                                                                                                                                                                                                                                             |
| **Evaluation metrics** | MAE (Mean Absolute Error) and RMSE (Root Mean Squared Error)                                                                                                                                                                                                                                                                |
| **Training frequency** | Weekly (every 7 days)                                                                                                                                                                                                                                                                                                       |

#### 2.2. Training Interface

- **Function name:** `train_model(train_data, config=None)` *(proposed in `docs/CONTRACTS.md`; not yet implemented as a separate code module)*

**Input:**

| Parameter      | Data type      | Description                                             |
| :------------- | :------------- | :------------------------------------------------------ |
| `train_data` | DataFrame      | Training dataset containing features and target         |
| `config`     | DICT (Or None) | Model training configuration (optional hyperparameters) |

**Output:**

| Field       | Data type | Description                                          |
| :---------- | :-------- | :--------------------------------------------------- |
| `model`   | OBJECT    | Trained model                                        |
| `metrics` | DICT      | Evaluation results on the test set (MAE, RMSE, etc.) |
| `params`  | DICT      | Hyperparameters used                                 |

**Training conventions:**

- **Train/test split:** Time-based split (split chronologically; define a cutoff between training and test data; do not split randomly).
- **Shuffle:** Disabled (`shuffle=False`) to prevent time-series leakage.
- **Random seed:** `42`
- **Model storage:** MLflow Model format (`mlflow.sklearn.log_model` or the corresponding flavor).

#### 2.3. Prediction Interface

- **Function name:** `predict(model, input_data)` *(proposed in `docs/CONTRACTS.md`; not yet implemented as a separate module)*

| Item                               | Agreed Approach                                                                                                                                                                                                                                                                                                                                                                                   |
| :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Input schema**             | `station_id` (STRING), `pm25_ug_m3` (FLOAT), `pm25_lag_1h` (FLOAT), `pm25_lag_3h` (FLOAT), `pm25_lag_24h` (FLOAT), `hour` (INT), `weekday` (INT), `month` (INT), (`temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`).                                                                             |
| **Input format**             | JSON / DataFrame                                                                                                                                                                                                                                                                                                                                                                                  |
| **Output schema**            | `request_id` (STRING), `status` (STRING), `model_name` (STRING), `model_version` (STRING), `model_alias` (STRING), `target_time` (STRING / ARRAY), và `predictions` (LIST[FLOAT]) |
| **Output format**            | JSON                                                                                                                                                                                                                                                                                                                                                                                              |
| **Batch prediction**         | Supported                                                                                                                                                                                                                                                                                                                                                                                         |
| **Missing feature handling** | Impute missing `pm25` lags using forward-fill / last known station value (or rolling mean); impute missing weather features using recent station median; reject request with HTTP 422/400 if core identifiers (`station_id`, `timestamp`) or all required features are missing. AI is responsible for encoding `station_id` in the model preprocessing pipeline before logging the model. |

**Example input:**

```json
{
  "features": [
    {
      "station_id": "beijing_Aotizhongxin",
      "pm25_ug_m3": 193.0,
      "pm25_lag_1h": 150.0,
      "pm25_lag_3h": 98.0,
      "pm25_lag_24h": 22.0,
      "hour": 23,
      "weekday": 3,
      "month": 12,
      "temperature_c": -3.4,
      "relative_humidity_pct": 73.26,
      "wind_speed_m_s": 1.8,
      "wind_direction_deg": 45.0,
      "precipitation_mm": 0.0
    }
  ]
}
```
**Example output:**

```json
{
  "request_id": "c1f8d4e2-8b09-4df8-7e41-28e441b209a1",
  "status": "success",
  "model_name": "pm25_forecasting",
  "model_version": "1",
  "model_alias": "champion",
  "target_time": "2026-11-28T16:00:00Z",
  "predictions": [185.4]
}
```

#### 2.4. Model Artifact

| Item                          | Agreed Approach                                                                                                                                           |
| :---------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Model format**        | MLflow Model format                                                                                                                                       |
| **Artifact storage**    | MinIO S3 (`s3://models/`)                                                                                                                               |
| **Model serialization** | MLflow flavors (cloudpickle / joblib through `mlflow.sklearn` or `mlflow.lightgbm`)                                                                   |
| **Model signature**     | Mandatory (inferred using `mlflow.models.infer_signature`)                                                                                              |
| **Dependencies**        | `requirements.txt` / `conda.yaml` generated automatically by MLflow, and the project lockfile `requirements-py311.lock`                             |
| **Required metadata**   | `model_name`, `model_version`, `training_timestamp`, `dataset_version`, `model_strategy`, `feature_schema_version`, `mae`, `rmse`, `persistence_mae`, `persistence_rmse` |

#### 2.5. Model Evaluation & Acceptance

| Criterion                          | Requirement                                                                                                                                                                                                                                                                     |
| :--------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Evaluation Metrics**       | MAE (µg/m³), RMSE (µg/m³)                                                                                                                                                                                                                                                   |
| **Baseline Model**           | Persistence Model                                                                                                                                                                                                                                                               |
| **Acceptance Condition**     | **Tier 1 (Persistence Gate):** On the same chronological test set, the candidate model must outperform the Persistence baseline on **both** MAE and RMSE (`candidate_mae < persistence_mae` and `candidate_rmse < persistence_rmse`). Candidates failing Tier 1 are rejected immediately without proceeding to Tier 2. |
| **Comparison with Champion** | **Tier 2 (Champion Gate):** Evaluated sequentially after passing Tier 1 on the same chronological test set. The candidate is eligible for promotion when its MAE is at least 2% lower than the `@champion` MAE, its RMSE is no more than 1% higher than the `@champion` RMSE, and it passes schema checks and the 500 ms serving-latency threshold. |
| **Model Approver**           | Hoàng Thiện; Minh Nguyệt                                                                                                                                                                                                                                                     |
| **AI handoff to MLOps:**     |                                                                                                                                                                                                                                                                                 |

- [X] Model artifact
- [X] Model signature
- [X] Training parameters
- [X] Evaluation metrics
- [X] Dataset version / reference
- [X] Source code / Git commit
- [X] Instructions for loading and predicting (`mlflow.pyfunc.load_model(...)` and FastAPI `POST /predict`)
- [X] Test input/output examples (13 PM2.5 features array -> list of float predictions)

*Confirmation: AI: KhiemVoTran | MLOps: Minh Nguyệt*

#### 2.5.1. Common Evaluation Set for Cross-Team Comparison (AI & Monitoring)

To ensure that AI policy experiments (`models/update_policies/`, `evaluate.py`), Data Pipeline / Replay evaluations (`ingest/replay_simulator.py`), and Monitoring/Rollback evaluations (`retraining/`, `scripts/rollback_watchdog.py`) report directly comparable metrics without sample-count mismatches (e.g., 7,556 vs. 7,942 vs. 1,988 samples), all teams **must** apply the following common evaluation set definition for Beijing PM2.5:

| Rule | Agreed Specification |
| :--- | :--- |
| **Stations & Evaluation Unit** | All **12 standardized Beijing monitoring stations** (`station_id`). Each prediction record corresponds to one **Station-hour** `(station_id, target_time)` with a 1-hour-ahead forecast horizon (`target_time = event_time + 1h`). |
| **Evaluation Time Windows** | - **Development / cross-team validation window:** Half-open UTC interval `[2015-11-01T00:00:00Z, 2015-12-01T00:00:00Z)` (exclusive upper bound), yielding **7,556** common Station-hour pairs per run across all 12 stations after applying the 72-hour tail cutoff and non-null supervised filtering (forecast timestamps `2015-11-01T00:00:00Z` through `2015-11-27T22:00:00Z`).<br>- **Final benchmark window:** Chronological test split up to `dataset_end` (`2017-02-28T15:00:00Z` UTC for the full Beijing dataset, or the configured half-open replay upper bound `end_utc`), using the identical 72-hour tail cutoff rule below. |
| **Mandatory 72-Hour Tail Cutoff** | Applied identically to **all three** label-delay settings (`0h`, `24h`, `72h`) and all teams: a forecast is eligible **only if** `forecast_time <= dataset_end - 72h` (equivalently `target_time < end_utc - 72h` via `ingest.replay_simulator.compute_common_target_cutoff`) **and** `label_available_time <= dataset_end`. |
| **Common Sample Intersection & Missing Values** | Exclude rows with missing current or target PM2.5 (`dropna(subset=["pm25_ug_m3", "actual_pm25_ug_m3"])`), then intersect eligible `prediction_id` values across all evaluated `policy × label_delay_hours` runs within the same seed (`42`) so every model and Persistence are scored on the exact same Station-hour set. |
| **Statistical Comparison Unit** | Paired policy comparisons (**Friedman**, then **Holm-adjusted Wilcoxon pairwise** tests in `evaluate.py`) use per-**Station** aggregates (`station_id`, `n = 12` stations) as the primary matched unit; Station-hour paired checks may be reported as supplementary sensitivity output. |
| **CPU Metric Scope Separation** | Report **Training/Retraining CPU** (`initial_train_cpu_seconds + retrain_cpu_seconds`, measured via `time.process_time()`, used by `evaluate.py`) separately from **Total Replay CPU** (`replay_cpu_seconds`, which includes inference and orchestration overhead). |

---

## PART 3. MLOPS

### 3. Model Registry Contract

*Responsible team: MLOps | Reviewing team: AI*

#### 3.1. MLflow Configuration

| Item                            | Agreed Approach                                                                                                   |
| :------------------------------ | :---------------------------------------------------------------------------------------------------------------- |
| **MLflow Tracking URI**   | `http://mlflow:5000` (inside Docker) or `http://localhost:5000` (host)                                        |
| **Backend Store**         | PostgreSQL (`postgresql+psycopg2://mlflow:mlflow123@postgres:5432/mlflow`)                                      |
| **Artifact Store**        | MinIO (`s3://models/` with endpoint `http://minio:9000`)                                                      |
| **Experiment name**       | `pm25_forecasting`   |
| **Registered model name** | `pm25_forecasting`  |
| **Model versioning**      | MLflow version number (auto-incremented: 1, 2, 3, ...)                                                            |
| **Model artifact format** | MLflow Model                                                                                                      |
| **Model signature**       | Mandatory                                                                                                         |

#### 3.2. Naming Conventions

| Object                     | Naming convention          | Example                                           |
| :------------------------- | :------------------------- | :------------------------------------------------ |
| **Experiment**       | snake_case                 | `pm25_forecasting`                              |
| **Registered model** | snake_case                 | `pm25_forecasting`                              |
| **Model version**    | Auto-incrementing integer  | `1`, `2`                                      |
| **Run name**         | `<model_type>-<purpose>` | `lightgbm-baseline`, `random-forest-baseline` |
| **Artifact**         | MLflow Model standard      | `model/model.pkl`, `MLmodel`                  |

#### 3.3. Model Lifecycle

| State / Alias                                       | Meaning                                                                             | Transition condition                                                                                                                                                                  |
| :-------------------------------------------------- | :---------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Candidate**                                 | A newly logged and registered model awaiting evaluation                             | Successfully registered in MLflow Registry without assigning `@champion`                                                                                                            |
| **Champion** *(alias `@champion`)*          | The model currently serving production traffic                                      | Passes Tier 1 (Persistence Gate) and Tier 2 (Champion Gate) plus schema/latency checks, and Serving reloads cleanly                                                                   |
| **Previous Champion** *(alias `@previous_champion`)* | The immediately preceding stable `@champion` retained for deterministic rollback | Automatically updated to point to the outgoing `@champion` version whenever a new candidate replaces an existing champion                                                             |
| **Archived**                                  | A previous model that is no longer serving                                          | Replaced when a new `@champion` is promoted or rolled back; versions rolled back due to post-deployment model quality/latency issues receive rollback rejection tags (see rules below) |

**Approval workflow for a new model:**

1. AI completes model training.
2. The model is logged to MLflow with parameters, metrics, signature, and artifact.
3. MLOps validates the artifact and signature.
4. AI and MLOps evaluate the results sequentially against Persistence (Tier 1) and `@champion` (Tier 2).
5. Before promoting an accepted candidate, MLOps assigns `@previous_champion` to the outgoing champion (if one exists) and moves the `@champion` alias to the candidate.
6. Serving loads (`POST /reload`) and verifies the new model version; if reload fails or loads the wrong version, Promotion Compensation (§6.3.1) runs immediately.

**Rollback tagging rules on Model Version:**

- When a promoted Model Version is rolled back due to **model quality degradation or serving-latency violations**, MLOps sets the following tags on that Model Version in MLflow Registry:
  - `rollback_rejected=true`
  - `rollback_reason=<short description>`
  - `rollback_at=<ISO 8601 UTC timestamp>`
- Any Model Version tagged `rollback_rejected=true` is excluded from automatic re-promotion.
- **Exception:** Do **not** attach `rollback_rejected=true` when rollback/compensation is triggered solely by a Serving reload failure or infrastructure/configuration error (see §6.3.1).

**Authorized approvers:** Hoàng Thiện; Minh Nguyệt

---

## PART 4. MLOPS → AI / DATA PIPELINE

### 4. Model Serving Contract

*Responsible team: MLOps | Consumer teams: AI, Data Pipeline*

#### 4.1. API Configuration

| Item                     | Agreed Information                                                            |
| :----------------------- | :---------------------------------------------------------------------------- |
| **Service name**   | Prediction API *(Swagger title in `serving/main.py`: "Prediction API")*   |
| **API framework**  | FastAPI                                                                       |
| **Base URL**       | `http://localhost:8000` (host) or `http://api:8000` (inside Docker)       |
| **Port**           | 8000                                                                          |
| **API endpoints**  | `/predict` (prediction), `/health` (health check), `/docs` (Swagger UI) |
| **HTTP methods**   | POST (`/predict`), GET (`/health`, `/`)                                 |
| **Content-Type**   | `application/json`                                                          |
| **Authentication** | None (internal Docker network phase)                                          |
| **Timeout**        | 30 seconds                                                                    |

#### 4.2. API Request

| Field          | Data type      | Required | Description                                                                             |
| :------------- | :------------- | :------- | :-------------------------------------------------------------------------------------- |
| `model_name` | STRING         | No       | Name of the model (defaults to `MODEL_NAME` from environment: `pm25_forecasting`)   |
| `features`   | OBJECT / ARRAY | Yes      | Array of observation feature samples (each sample contains 13 PM2.5 & weather features) |
| `timestamp`  | STRING         | No       | Request submission timestamp (optional)                                                 |

#### 4.3. API Response

| Field           | Data type             | Description                                                                          |
| :-------------- | :-------------------- | :----------------------------------------------------------------------------------- |
| `request_id`    | STRING                | Unique request identifier (UUID) generated for distributed tracing and log auditing  |
| `status`        | STRING                | Processing status of the prediction request (`"success"`)                          |
| `model_name`    | STRING                | Name of the registered model serving predictions (`"pm25_forecasting"`)            |
| `model_version` | STRING                | Specific version of the registered model deployed in serving (e.g. `"1"`, `"2"`)    |
| `model_alias`   | STRING                | Active model registry alias deployed in serving (`"champion"`)                     |
| `target_time`   | STRING / LIST[STRING] | Forecast target timestamp (typically `event_time + 1h`, e.g. `"2026-11-28T16:00:00Z"`) |
| `predictions`   | LIST[FLOAT]           | List of forecasted PM2.5 concentrations in µg/m³ (non-negative floats)             |

**Example response:**

```json
{
  "request_id": "c1f8d4e2-8b09-4df8-7e41-28e441b209a1",
  "status": "success",
  "model_name": "pm25_forecasting",
  "model_version": "1",
  "model_alias": "champion",
  "target_time": "2026-11-28T16:00:00Z",
  "predictions": [38.5]
}
```

#### 4.4. Error Handling

| HTTP status   | Scenario                              | Handling                                                                                                                               |
| :------------ | :------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------- |
| **400** | Invalid input                         | Return `{"detail": "Features array is empty or invalid format"}`                                                                     |
| **404** | Model not found                       | Return `{"detail": "Model pm25_forecasting@champion not found in registry"}`                                                         |
| **422** | Invalid schema / Unprocessable Entity | Return detailed schema-validation errors from FastAPI/Pydantic (or when the feature dimensionality does not match the expected input). |
| **500** | Internal error                        | Catch the exception, log the system error, and return `{"detail": str(exc)}`.                                                        |
| **503** | Model unavailable                     | Return `{"detail": "Model is not loaded"}` when the model has not been initialized successfully.                                     |

#### 4.5. Model Loading

| Item                                              | Approach                                                                                                          |
| :------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------- |
| **Load model from**                         | MLflow Model Registry using URI `models:/{MODEL_NAME}@{MODEL_ALIAS}` or `MODEL_URI`                           |
| **Model version selection**                 | Through the model alias (default: `champion`) or the `MODEL_ALIAS` environment variable                       |
| **Model alias**                             | `champion`                                                                                                      |
| **Reload after a new version is available** | Call `POST /reload` on the service or restart the API container.                                                |
| **Model rollback**                          | MLOps changes the `champion` alias in the MLflow UI to the desired previous version and calls `POST /reload`. |

*Confirmation: AI: Hoàng Thiện | MLOps: Minh Nguyệt (MLOps Lead)*

---

## PART 5. ALL TEAMS

### 5. Monitoring & Observability Contract

*Infrastructure owner: MLOps | Signal providers: AI, Data Pipeline*

#### 5.1. Monitoring Metrics

The table below distinguishes implemented monitoring from pending integrations. Implementation and verification on the monitoring branch do not imply team approval of proposed shared interfaces.

| Metric name | Description | Unit / Type | Responsible team | Implementation status and scope |
|---|---|---|---|---|
| `model_prediction_error` | Absolute error between prediction and matching actual label | µg/m³ / Histogram | AI / MLOps | Implemented in `scripts/replay_prediction_metrics.py`. Recorded only after the matching label arrives. Verified through OTel -> Collector -> Prometheus using replay predictions from the Serving API. The Sprint 1 demo uses the separate name `prediction_error`. |
| `model_prediction_squared_error` | Squared error between prediction and matching actual label | (µg/m³)² / Histogram | AI / MLOps | Implemented for deriving RMSE from histogram sum/count. |
| `model_prediction_label_delay_seconds` | Simulated label arrival time minus target time | Seconds / Histogram | AI / MLOps | Implemented in replay monitoring. Excludes the one-hour forecast horizon. OTel instrument: `model_prediction_label_delay`, unit `s`. |
| `model_mae` | Mean absolute error over the selected observation population | µg/m³ / Derived value | AI / MLOps | Calculated in Grafana from absolute-error histogram sum/count; not directly exported as a gauge. |
| `model_rmse` | Root mean squared error over the selected observation population | µg/m³ / Derived value | AI / MLOps | Calculated in Grafana as the square root of squared-error histogram sum/count; not directly exported as a gauge. |
| `drift_detected_total` *(docs: `drift_alerts_total`)* | Number of detected live drift events | Events / Counter | AI | Live event export remains pending. The offline AI snapshot gauges below do not replace this counter. |
| `model_retrain_total` *(docs: `retrain_events_total`)* | Successful Registry promotions followed by verified Serving reload | Events / Counter | MLOps | Instrument implemented; exported name verified using a diagnostic zero observation. Offline accepted updates must not increment it. |
| `model_retrain_duration_seconds` | Training-only CPU reported by `train.py` | CPU seconds / Histogram | MLOps | Recorded by the training observer after the trainer returns an artifact containing valid `train_cpu_seconds`. Manual MLflow exports are historical snapshots, not new training attempts. |
| `model_retrain_cpu_seconds_total` | CPU consumed by the orchestrator process for non-skipped workflow attempts | CPU seconds / Counter | MLOps | Includes in-process training and orchestration work; excludes child-process CPU. Exported name verified using a diagnostic zero observation. |
| `model_validation_mae` | Historical validation MAE from one selected MLflow run | µg/m³ / Gauge | AI / MLOps | Snapshot exporter and Grafana dashboard verified. `validation_role` distinguishes `candidate` and `persistence`. Both values and training CPU must come from the same run. |
| `model_prediction_duration_seconds` | Processing latency for one `/predict` request | Seconds / Histogram | MLOps | Implemented in Serving; exported name verified on Collector. |
| `model_predictions_total` | Number of individual predictions produced | Predictions / Counter | MLOps | Implemented in Serving. A batch request can produce multiple predictions. |
| `model_prediction_errors_total` | Number of Serving HTTP 5xx errors | Errors / Counter | MLOps | Implemented in Serving; exported name verified on Collector. |
| `model_prediction_invalid_total` | Number of invalid model outputs before clamping | Outputs / Counter | MLOps | Counts NaN, infinity, negative values, or values above 1000; exported name verified on Collector. |
| `process_cpu_seconds_total` | CPU consumed by a monitored process | CPU seconds / Counter | MLOps | Availability depends on the configured process collector. Container CPU requires separate container metrics; this signal was not verified by the replay metric checks. |
| `process_resident_memory_bytes` | Resident memory used by a monitored process | Bytes / Gauge | MLOps | Availability depends on the configured process collector. This signal was not verified by the replay metric checks. |
| `data_missing_rate` | Proportion of missing data in a batch or time window | % / Gauge | Data Pipeline | Computed offline via `ingest/verify_vietnam_data.py`; streaming OTel export remains pending. |
| `data_late_records_total` | Number of records arriving later than expected | Records / Counter | Data Pipeline | Streaming export and verification remain pending. |

> **Fast Path Monitoring - proposed, pending validation:** Specific regression thresholds and automated actions remain subject to experimental validation. Implemented latency/error instruments do not establish that alert rules or automated responses are configured.

##### Sprint 2 implementation clarification

Status: Proposed - pending team review.

The following describes the monitoring branch implementation. It does not imply approval of new shared interfaces or completion of all Sprint 2 integrations.

**OTel naming convention:**

- Counter instrument names omit `_total`.
- Time instrument names omit `_seconds` and declare `unit="s"`.
- The Prometheus exporter adds the applicable unit and type suffixes.
- Instrument names and exported Prometheus names must be documented separately.
- Verify exported names on the Collector `/metrics` endpoint before changing dashboard queries.

**Verified mappings on Collector `/metrics`:**

| OTel instrument | Unit | Prometheus metric family |
|---|---|---|
| `model_predictions` | Not specified | `model_predictions_total` |
| `model_prediction_errors` | Not specified | `model_prediction_errors_total` |
| `model_prediction_invalid` | Not specified | `model_prediction_invalid_total` |
| `model_prediction_duration` | `s` | `model_prediction_duration_seconds` |
| `model_retrain_duration` | `s` | `model_retrain_duration_seconds` |
| `model_retrain_cpu` | `s` | `model_retrain_cpu_seconds_total` |
| `model_retrain` | Not specified | `model_retrain_total` |

Histogram families expose `_bucket`, `_sum`, and `_count` series.

The workflow CPU and promotion counter names were verified using diagnostic zero observations. This verifies naming, not completion of a successful retraining or promotion workflow.

**CPU measurement boundaries:**

- Training CPU uses the `train_cpu_seconds` measurement produced by `train.py`.
- The training observer records it only after the trainer returns an artifact containing a valid measurement.
- If training or a later step fails before the artifact is returned, the training histogram may have no observation. Absence must not be interpreted as zero CPU.
- Orchestrator CPU uses `time.process_time()` in the orchestrator process for non-skipped workflow attempts.
- Because `TrainPyTrainer` calls `train_model()` in-process, orchestrator CPU already includes training CPU plus other work performed in that process.
- Never add training CPU to orchestrator CPU; this would double-count training.
- Orchestrator CPU excludes CPU consumed by child processes, including the registration and candidate-verification scripts.
- AI replay update CPU includes in-process training and candidate evaluation. Do not compare it directly with orchestrator CPU as if their scopes were identical.
- Initial-model CPU is reported separately from subsequent update costs.
- The workflow-attempt counter carries a `status` label; the current workflow CPU counter does not.
- Histogram counts, workflow-attempt counts, offline accepted updates, and Registry promotions are distinct quantities.
- Manual exports from MLflow are historical snapshots, not additional training attempts. Re-exporting a run must not be counted as another retrain.
- The Training Run Snapshot dashboard displays CPU and candidate/Persistence validation MAE from one selected MLflow run. It does not establish promotion eligibility.
- Manual snapshot exports and live training observations must not be summed as if they represented distinct training work.

**Delayed-label scoring and comparison:**

- Record prediction error only after the matching label becomes available.
- Missing labels do not produce zero error.
- In the replay experiment, label delay is measured from `target_time`; the one-hour forecast horizon is separate.
- Final policy comparisons require the same prediction/label population.
- Cumulative curves at intermediate replay times may contain different matured-label populations across delay settings.
- Offline accepted updates are experimental model changes, not Registry promotions.
- Historical comparison charts use simulated time stored in PostgreSQL. Live Prometheus charts use telemetry collection time.
- The current policy comparison is offline; HTTP Serving integration remains pending.

**Labels and environment - pending team confirmation:**

- Serving prediction counters include `station_id`.
- Replay absolute-error, squared-error, and label-delay observations include the `station_id` of the matched prediction.
- Replay created/matched/pending counters and training CPU remain aggregated without `station_id`.
- Overall MAE is calculated from the sum of absolute errors divided by the matched-label count across stations.
- Overall RMSE is calculated as `sqrt(sum(squared errors) / matched-label count)` across stations.
- Do not average station-level MAE or RMSE to obtain overall metrics.
- Current replay quality dashboard queries select station-labelled series to exclude legacy aggregate series and avoid double-counting.
- Proposed implementation choice: serving defaults to `demo` for compatibility. Replay deployments explicitly set `ENVIRONMENT=replay`.
- The environment label alone does not indicate whether the model or input data is synthetic. Verification notes must state this explicitly.
- Run IDs, request IDs, timestamps, sample IDs, attempt IDs, and raw error messages must not be used as metric labels.

**AI replay snapshot metrics - proposed, pending team review:**

| OTel instrument | Unit | Prometheus metric | Type | Scope |
|---|---|---|---|---|
| `ai_replay_drift_events` | Not specified | `ai_replay_drift_events` | Gauge | Detected drift events in the selected offline replay. |
| `ai_replay_update_attempts` | Not specified | `ai_replay_update_attempts` | Gauge | All training attempts, including rejected and failed attempts. |
| `ai_replay_update_outcomes` | Not specified | `ai_replay_update_outcomes` | Gauge | Attempt counts by `outcome`: accepted, rejected, failed. Accepted does not imply Registry promotion. |
| `ai_replay_initial_cpu` | `s` | `ai_replay_initial_cpu_seconds` | Gauge | Initial-model training CPU, reported separately. |
| `ai_replay_update_attempt_cpu` | `s` | `ai_replay_update_attempt_cpu_seconds` | Gauge | Whole update-attempt CPU, including training, replay evaluation and additional overhead. Not directly comparable with orchestrator CPU. |
| `ai_replay_update_fit_cpu` | `s` | `ai_replay_update_fit_cpu_seconds` | Gauge | RC2 cumulative estimator-fit CPU for update attempts; nested within whole-attempt CPU. |
| `ai_replay_candidate_evaluation_cpu` | `s` | `ai_replay_candidate_evaluation_cpu_seconds` | Gauge | RC2 cumulative replay candidate-evaluation CPU; nested within whole-attempt CPU. |

- These are snapshot gauges, not live event counters. Do not apply `rate()` or `increase()`.
- They do not replace the proposed live `drift_detected_total` counter or the Registry promotion counter.
- Re-exporting the same result sets values again without incrementing them.
- Within one exporter resource and label set, a new snapshot replaces the previous snapshot.
- RC2 snapshot exports require `experiment_id`, `training_window_days` and `delay_hours` to distinguish scenarios. The legacy `ReplayResult` API accepts either all three or none; omit them only for one isolated scenario. These gauges are snapshots, not a history store.
- Application labels are `model_name`, `environment`, `dataset`, `policy`, and `source`; RC2 also uses `experiment_id`, `training_window_days`, and `delay_hours`. Outcome series additionally use `outcome`. Run/execution IDs remain provenance fields in PostgreSQL, not metric labels.
- `source="ai_replay_snapshot"`.
- The adapter validates per-attempt CPU and checks its sum against `ReplayResult.retraining_cpu_seconds`.
- Rejected and failed attempts retain their reported CPU costs.
- Accepted, rejected, and failed outcomes are mutually exclusive and sum to the attempt count. Explicit event `outcome` takes precedence: a post-fit evaluation exception is failed even when `training_succeeded=true`. Legacy objects without `outcome` retain the previous boolean classification.
- Unit tests and compatibility with the AI `ReplayResult` dataclass passed.
- Exported names and values were verified through OTLP -> Collector -> Prometheus using synthetic data under `environment="monitoring_test"`.
- Synthetic verification values are not experimental results.
- RC2 artifacts have been independently reconciled and imported locally into PostgreSQL: 24 configurations, 99 attempts (8 accepted / 91 rejected / 0 failed), and 53 drift events.
- `scripts/export_ai_history_snapshot.py` validates extended history and exports the latest row for one explicitly selected scenario. It omits initial CPU because that field is absent from extended history. No retraining or live event counter is triggered.
- The CLI and real OTel SDK collection are covered by tests. RC2 365d/24h/Drift-triggered was verified through local OTLP -> Collector -> Prometheus: 5 attempts, 5 drift events, 1 accepted, 4 rejected and 0 failed. This is historical artifact export, not live workflow/HTTP integration.

**RC2 offline history and CPU boundaries:**

- `monitoring.policy_history` stores the nine-column RC2 error/fit-CPU history under separate `nov2015_ai_rc2_90d` and `nov2015_ai_rc2_365d` experiment IDs.
- `monitoring.ai_extended_history` stores execution provenance, explicit outcomes, cumulative drift and additional CPU scopes. Each window contains 8640 hourly rows across 12 configurations; January and RC1 experiments are preserved.
- Dashboard `ai-development-cost.json` shows MAE, RMSE, update fit CPU, attempts, drift and offline outcomes on the November 2015 simulation clock.
- `retrain_cpu_seconds` in RC2 monitoring history is fit-only. The similarly named evaluator field has whole-attempt scope; do not substitute it.
- Fit CPU and replay candidate-evaluation CPU are nonoverlapping components nested in whole-attempt CPU. Their sum need not equal whole-attempt CPU because additional overhead includes trainer-internal validation and preparation. Never add a component to its enclosing CPU measurement.
- Attempts and drift cover the full original replay, including after the common forecast cutoff. No-update update CPU/counts are measured absent attempts; unavailable retained initial fit CPU remains null.
- RC2 mixes new executions and retained no-update runs; hardware/load parity is not established. This is development evidence, not the final research matrix or a Registry promotion demonstration.

#### 5.2. Metric Labels

Application labels are metric-specific. Not every metric carries every label listed below. New label conventions remain proposed pending team review.

| Label | Data type | Description and applicability |
|---|---|---|
| `model_name` | STRING | Model identifier, for example `pm25_forecasting`. |
| `model_version` | STRING | Concrete model version associated with Serving or prediction observations. Not required on every metric. |
| `environment` | STRING | Deployment or verification context: `demo`, `replay`, `staging`, `production`, or diagnostic `monitoring_test`. This label alone does not identify synthetic data. |
| `station_id` | STRING | Station associated with Serving prediction counters or matched-label replay quality observations. Not attached to aggregate replay created/matched/pending counters or CPU metrics. |
| `policy` | STRING | Actual policy identifier associated with the observation. A manual snapshot uses the explicitly supplied policy; the exporter does not infer it. |
| `dataset` | STRING | Dataset identifier on AI replay snapshot metrics, for example `beijing` or `elec2`. |
| `experiment_id` | STRING | Bounded, curated experiment identifier for offline AI snapshots; not a per-execution ID. |
| `training_window_days` | INTEGER | AI snapshot training window: 90 or 365 days. |
| `delay_hours` | INTEGER | Additional AI snapshot label delay: 0, 24 or 72 hours; forecast horizon is separate. |
| `source` | STRING | Measurement origin on snapshot metrics: `mlflow_snapshot` or `ai_replay_snapshot`. |
| `validation_role` | STRING | Role on `model_validation_mae`: `candidate` or `persistence`. |
| `outcome` | STRING | AI replay snapshot outcome: `accepted`, `rejected`, or `failed`. Acceptance does not imply Registry promotion. |
| `status` | STRING | Workflow-attempt status. The current workflow CPU counter does not carry this label. |
| `trigger_type` | STRING | Trigger category attached to workflow-attempt observations. |

**Label scope and cardinality:**

- These labels describe application metrics; they are not mandatory on every instrument.
- Replay absolute-error, squared-error, and label-delay observations retain the station of the matched prediction.
- Overall quality queries aggregate histogram sums and counts across stations. Do not average station-level MAE or RMSE.
- Current replay quality dashboard queries select station-labelled series to exclude legacy aggregate series.
- Run IDs, request IDs, timestamps, sample IDs, attempt IDs, and raw error messages must not be metric labels.
- Prometheus and the Collector may add infrastructure labels such as `job`, `instance`, and `exported_job`; these are separate from application labels.
- Snapshot metrics do not preserve separate experiment or label-delay histories when scenarios share the same exporter resource and application labels.

**Environment convention - pending team confirmation:**

- Serving defaults to `demo` for compatibility.
- Replay deployments explicitly set `ENVIRONMENT=replay`.
- Synthetic AI snapshot verification uses `environment="monitoring_test"`.
- The environment label alone does not establish whether predictions, input data, or metric values are real or synthetic. Verification notes must state this explicitly.

**Collection and export:**

- Prometheus scrape interval: `5s`, configured in `infra/observability/prometheus.yml`.
- OTel export intervals are configured per producer. The `2000ms` interval in `metrics_demo.py` is not a stack-wide guarantee.
- Monitoring stack: Python OpenTelemetry SDK -> OpenTelemetry Collector (`otel-collector:4317` gRPC / `8889` Prometheus exporter) -> Prometheus (`prometheus:9090`) -> Grafana (`grafana:3000`).

**Grafana dashboards:**

Dashboard definitions are stored under `infra/observability/grafana/dashboards/`.

| File | Purpose | Time basis |
|---|---|---|
| `prediction-error.json` | Sprint 1 prediction-error demo | Telemetry collection time |
| `real-api-replay.json` | Serving API replay quality and separate training CPU observations | Telemetry collection time |
| `policy-replay-comparison.json` | Offline policy history read from PostgreSQL | Simulated replay time |
| `training-run-snapshot.json` | Training CPU and candidate/Persistence validation MAE from one selected MLflow run | Snapshot collection time |
| `ai-development-history.json` | Historical RC1 prediction-only evidence; incomplete configuration coverage | Simulated replay time |
| `ai-development-cost.json` | RC2 quality, update fit CPU, attempts, drift and explicit outcomes | Simulated replay time |

- Provisioned JSON files contain dashboard configuration, not metric or experiment data.
- Training snapshots are historical measurements; their collection time is not the original training time.
- Dashboard edits saved in Grafana do not automatically update the provisioned JSON files in the repository.

#### 5.3. Alert Rules
The rules below describe intended alert conditions and actions. Metric export and dashboard verification do not establish that these rules are configured, validated, or connected to notification delivery.

This monitoring update does not change alert thresholds or automated actions. AI replay snapshot gauges must not be treated as live drift events or used to trigger production retraining.

| Alert Name                      | Trigger Condition                                                           | Responsible Team | Action                                                                                            |
| :------------------------------ | :-------------------------------------------------------------------------- | :--------------- | :------------------------------------------------------------------------------------------------ |
| **High Prediction Error** | Rolling 15-minute MAE > 50 µg/m³ or > 2x baseline MAE                     | AI               | Send alert, investigate model performance, and evaluate whether retraining is required.           |
| **Drift Detected**        | ADWIN or DDM algorithm signals statistically significant distribution shift | AI               | Analyze data/concept drift and trigger model evaluation or retraining if necessary.               |
| **Retraining Failed**     | Retraining script exits with a non-zero code                                | MLOps            | Send alert to Slack/Email and preserve the current champion model.                                |
| **High CPU Usage**        | Serving container CPU > 80% for 5 minutes                                   | MLOps            | Send alert, inspect container load, and scale if needed.                                          |
| **High Memory Usage**     | Serving container RAM > 85% for 5 minutes                                   | MLOps            | Send alert and check for memory leaks during model loading.                                       |
| **Data Quality Issue**    | Missing value rate > 10% or schema validation failure in incoming batch     | Data Pipeline    | Send alert, investigate data quality issues, and prevent invalid data from entering the pipeline. |
| **Fast Path Regression** *(Proposed)* | *Unfinalized — pending experimental validation (e.g., short-window latency/error spike)* | AI / MLOps       | **Proposed only:** Thresholds and automated Fast Path actions are not finalized yet and await testing. |

---

## PART 6. AI ↔ MLOPS

### 6. Drift Detection & Retraining Contract

#### 6.1. Drift Event

- **Drift detection team:** AI
- **Event receiving team:** MLOps

*(AI label-free drift detection in `notebooks/label_free_detection_prototype/label_free_drift_detection.ipynb` standardizes the **`drift_event/1.0`** JSON payload; `RetrainingRequest.from_drift_event()` in `retraining/types.py` also remains backwards-compatible with Watchdog flat fields `timestamp` and `trigger_retraining`.)*

**Standardized `drift_event/1.0` payload (AI, PR #74):**

| Field / Path             | Data type | Description                                                                                 |
| :----------------------- | :-------- | :------------------------------------------------------------------------------------------ |
| `schema_version`         | STRING    | `"drift_event/1.0"`                                                                         |
| `event_id`               | STRING    | Deterministic window ID: `<dataset>:<detector>:w<window_index>`                             |
| `dataset`, `detector`    | STRING    | Dataset name (e.g., `Beijing`) and detector identifier (e.g., `ks_harmonic_neff`)           |
| `detected_at.time`       | TIMESTAMP | ISO-8601 end-of-window timestamp (`window.end_time`); mapped to `RetrainingRequest.requested_at` (naive timestamps normalized to UTC) |
| `window`                 | OBJECT    | `index`, `start_idx`, `end_idx`, `start_time`, `end_time`                                   |
| `reference`, `signal`    | OBJECT    | Reference window config and detector score/threshold metadata                               |
| `drifted_features`       | ARRAY     | Feature names exceeding per-feature `alpha`                                                 |
| `severity`               | STRING    | `"low"`, `"medium"`, or `"high"`                                                            |
| `episode`                | OBJECT    | Consecutive drift alert episode (`id`, `is_start`)                                          |
| `retrain.trigger`        | BOOLEAN   | Whether MLOps should initiate retraining (`true`/`false`); mapped to `trigger_retraining`   |
| `retrain.suppressed_by`  | STRING?   | `null`, `"same_episode"`, or `"cooldown"` (`cooldown_windows` recorded alongside)           |

**Legacy / Watchdog flat fields (also accepted by `RetrainingRequest.from_drift_event()`):**

| Field                  | Data type | Description                                                                           |
| :--------------------- | :-------- | :------------------------------------------------------------------------------------ |
| `event_id`           | STRING    | stream_id｜detector｜event_type｜sample_index                                   |
| `event_type`         | STRING    | `drift_detected`, `drift_check_ok`, or `drift_warning`                        |
| `model_name`         | STRING    | Name of the PM2.5 forecasting model (e.g., `pm25_1h_forecaster`)                    |
| `model_version`      | STRING    | Version of the active model being monitored                                           |
| `detector`           | STRING    | `ADWIN`, `DDM`, `PSI`, `mae_threshold` + `IsolationForest`, `PCA`, `KS` |
| `drift_type`         | STRING    |  `concept_drift`, `data_drift`, or `none`          |
| `timestamp`          | TIMESTAMP | ISO-8601 timestamp when the drift event occurred                                      |
| `trigger_retraining` | BOOLEAN   | Whether MLOps should initiate a model retraining job (`true`/`false`)             |

#### 6.2. Retraining Policy

| Item                                  | Agreed Approach                                                                                                |
| :------------------------------------ | :------------------------------------------------------------------------------------------------------------- |
| **Retraining trigger**          | Drift-triggered (`trigger_retraining = true`) or scheduled periodic retraining                               |
| **Drift threshold**             | Rolling MAE exceeds baseline threshold (e.g., >15–20% degradation) or PSI > 0.2 on key PM2.5/weather features |
| **Periodic retraining**         | Enabled — weekly (every 7 days)                                                                               |
| **Drift-triggered retraining**  | Enabled — triggered when `trigger_retraining` is `true` (subject to cooldown)                             |
| **Label delay**                 | 1 hour (actual PM2.5 becomes available 1 hour after forecast timestamp)                                        |
| **Minimum training samples**    | 720 hourly records (~30 days) for PM2.5                                                                        |
| **Retraining dataset window**   | Last 365 days of hourly data (updated from 90 days per Sprint 2 review; chronological split; no shuffling) |
| **Retraining frequency**        | Weekly scheduled; drift-triggered capped at once per 24h retraining cooldown                                                                      |
| **Cooldown independence**       | The **24-hour retraining cooldown** applies only to drift-triggered retraining and is **independent of the 30-minute rollback cooldown** (§6.3). |
| **Retraining failure handling** | Preserve current `@champion` model, log stacktrace, and send alert notification to Slack/Email.                                                 |

#### 6.3. Model Replacement

| Item                                        | Requirement                                                                                                                                                                                                                                                                                                                                    |
| :------------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **New model evaluator(s)**            | AI evaluation module & MLOps runner evaluating candidate vs. Persistence (Tier 1) and `@champion` (Tier 2) on recent chronological validation set                                                                                                                                                                                            |
| **Comparison with current model**     | Benchmark candidate against current `@champion` on the same recent PM2.5 validation window using MAE, RMSE, schema checks, and serving latency                                                                                                                                                                                               |
| **Acceptance criteria**               | **Tier 1:** Candidate MAE and RMSE must both be lower than Persistence baseline. **Tier 2:** On the same chronological test set, candidate MAE must be at least 2% lower than champion MAE and candidate RMSE must be no more than 1% higher than champion RMSE. Candidate must also pass schema checks and the 500 ms serving-latency threshold. |
| **Authority to promote the champion** | MLOps Lead (Nguyệt) and AI Lead (Thiện)                                                                                                                                                                                                                                                                                                      |
| **Rollback condition**                | Roll back to `@previous_champion` (previous stable version) if serving latency exceeds 500 ms or production quality degrades beyond the calibrated threshold (calibrated using the champion's error on Hoàng Thiện's 102,298-sample test set; do not derive it from the one-week sample). MLOps restores `@champion` to the previous stable version and calls `POST /reload`. |
| **Rollback cooldown**                 | **30 minutes** between standard post-deployment quality/latency rollbacks (independent of the 24-hour retraining cooldown in §6.2). Promotion Compensation (§6.3.1) is exempt from this cooldown.                                                                                                                                             |
| **Rollback tagging**                  | When rolling back due to model quality or latency violations, MLOps tags the rejected Model Version in MLflow Registry with `rollback_rejected=true`, `rollback_reason`, and `rollback_at` (ISO 8601 UTC) to prevent automatic re-promotion.                                                                                                    |
| **Retraining history retention**      | Retain experiment logs, evaluation metrics, and model versions in MLflow for at least 90–180 days (always keeping `@champion`, `@previous_champion`, and last known good version)                                                                                                                                                           |

#### 6.3.1. Promotion Compensation

When `@champion` alias promotion in MLflow Registry has already been attempted or completed, the workflow must protect Serving from remaining in an inconsistent state:

- **Serving reload failure after promotion:** If promotion succeeds in MLflow Registry but `POST /reload` on Serving fails (e.g., timeout, connection error, or HTTP 5xx), immediately restore the prior `@champion` (`@previous_champion`) in MLflow Registry.
- **Serving loads unexpected version:** If `POST /reload` completes but Serving reports an active `model_version` that does not match the newly promoted candidate version, immediately restore the prior `@champion` (`@previous_champion`).
- **No prior Champion existed:** If there was no previous `@champion` before the promotion attempt (initial deployment), remove/delete the `@champion` alias from MLflow Registry instead of pointing to a non-existent version.
- **Post-restore Serving reload and verification:** After restoring the prior `@champion` alias (when a previous Champion existed), immediately call `POST /reload` on Serving and verify (via reload response / `GET /health`) that Serving is actively running the restored previous Champion version.
- **No rejection tags on infrastructure/Serving errors:** Do **not** attach `rollback_rejected=true` to the candidate Model Version if the failure was caused solely by Serving or infrastructure/configuration issues (rather than model quality or latency defects).
- **Cooldown exemption vs. Circuit Breaker:** Promotion Compensation bypasses the standard 30-minute rollback cooldown so broken promotions are reverted immediately; however, bypassing the rollback cooldown does **not** disable the Circuit Breaker (repeated compensation or Serving failures must still trip alerts and halt further automated promotions until inspected).

#### 6.4. Retraining Workflow

1. AI detects drift.
2. AI publishes a drift event.
3. MLOps records the event.
4. The policy determines whether retraining is required.
5. AI performs model training.
6. MLOps logs and registers the model.
7. AI and MLOps evaluate the new model.
8. MLOps deploys the new model or rolls back.

*(Current status: Draft / Not Yet Automated – This workflow has not yet been implemented as an automated process.)*

---

## PART 7. INTEGRATION & WORKING AGREEMENT

### 7. Inter-Team Working Rules

#### 7.1. Parallel Development

| Team                    | Mock component used                                                                                                                     | Actual component to be delivered                                                                             |
| :---------------------- | :-------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| **Data Pipeline** | Sample CSV files (`data/sample/beijing_multisite_features.csv`, `openaq_pm25_hanoi_hcmc.csv`, `openmeteo_weather_hanoi_hcmc.csv`) | Standard Feature Table in MinIO Parquet (`s3://raw/`, `s3://features/`) and the data update pipeline     |
| **AI**            | Sample features / dummy data (`data/sample/*.csv`)                                                                                    | Model training script (`models/train.py`) and drift detection code                                         |
| **MLOps**         | Dummy sklearn model (`models/dummy_model_mlflow.py`)                                                                                  | Model Registry (MLflow), Serving API (`serving/main.py`), and Monitoring Stack (OTel, Prometheus, Grafana) |

#### 7.2. Repository Conventions

*(Based on `CONTRIBUTING.md` and `docs/CONTRACTS.md`.)*

| Item                              | Rule                                                                                                                                                                                                                                 |
| :-------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Branch naming**           | Format: `<type>/<short-description>`. Types: `feat`, `fix`, `docs`, `test`, `ci`, `chore`, `refactor` (lowercase and concise). Example: `feat/kafka-ingestion`                                                     |
| **Commit format**           | Conventional Commits: `<type>(<scope>): <description>`. Example: `feat(ingest): add Kafka producer`, `fix(models): correct evaluation`                                                                                         |
| **Pull Request template**   | Use the configured template at `.github/PULL_REQUEST_TEMPLATE.md`.                                                                                                                                                                 |
| **Minimum reviewers**       | At least one other team member must approve each Pull Request before it can be merged.                                                                                                                                               |
| **Code formatting**         | Use Ruff (`ruff check .`, `ruff format .`) and pre-commit hooks (`.pre-commit-config.yaml`).                                                                                                                                   |
| **Testing requirements**    | Use Pytest (`pytest -v`). Test files must be located in `tests/` and follow the `test_*.py` naming convention.                                                                                                                 |
| **Contract change process** | Follow these 7 steps: (1) Describe the change → (2) Identify affected teams → (3) Discuss the change → (4) Record it in the documentation → (5) Update mocks/code → (6) Create a PR → (7) Obtain approval from affected teams. |

#### 7.3. Integration Testing

| Test case                                 | Expected result                                 | Responsible team | Current status                                                                                                                     |
| :---------------------------------------- | :---------------------------------------------- | :--------------- | :--------------------------------------------------------------------------------------------------------------------------------- |
| **Data Pipeline provides features** | Data can be read with the correct schema        | Data Pipeline    | **TESTS AVAILABLE** (`tests/test_feature_contract.py`, `tests/test_vietnam_data.py`, `tests/test_vietnam_pipeline.py`) |
| **AI trains a model**               | Model is trained successfully                   | AI               | **EXPERIMENTS AVAILABLE** (`models/pm25-baseline.ipynb` and `models/dummy_model_mlflow.py`)                              |
| **MLOps registers a model**         | A model version is available in MLflow          | MLOps            | **TEST AVAILABLE** (`models/register_model.py`)                                                                            |
| **API prediction**                  | Prediction is returned using the correct schema | MLOps            | **CODE AVAILABLE** (`serving/main.py` runs with a dummy model)                                                             |
| **Drift event**                     | MLOps receives the event                        | AI / MLOps       | Pending - Sprint 2 *(No integration code yet.)*                                                                                  |
| **Retraining**                      | A new model is logged                           | AI / MLOps       | Pending - Sprint 2 *(No automated pipeline yet.)*                                                                                |
| **Monitoring**                      | Metrics are displayed in Grafana                | MLOps            | **TESTED** (OTel/Prometheus/Grafana stack + `prediction-error.json` dashboard + `metrics_demo.py`)                       |

---

## PART 8. DECISION LOG

### 8. Agreed Decisions

| No. | Topic                        | Final decision                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | Confirming teams         | Date               |
| :-- | :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :----------------------- | :----------------- |
| 1   | **Feature Table**      | Standardize 8 base columns (`station_id`, `event_time`, `pm25_ug_m3`, `temperature_c`, `relative_humidity_pct`, `wind_speed_m_s`, `wind_direction_deg`, `precipitation_mm`) and 15 engineered columns in `pm25_hourly_features` (adding lags 1h/3h/24h, rolling means 3h/24h, `hour`, `weekday`). Use UTC ISO 8601 timestamps and store Parquet files in MinIO S3 (`s3://raw/`, `s3://features/`). Do not impute missing values in the adapter layer. | Data Pipeline, AI, MLOps | 2026-11-21         |
| 2   | **Model Interface**    | Forecast PM2.5 one hour ahead. LightGBM is the primary experimental model; Persistence is the baseline. Evaluation metrics are MAE and RMSE. Store models in MLflow Model format.                                                                                                                                                                                                                                                                                               | AI, MLOps                | 2026-11-21         |
| 3   | **Model Registry**     | Use MLflow with PostgreSQL as the backend store and MinIO S3 bucket `models` (`s3://models/`) as the artifact store. Use auto-incrementing versions and the `@champion` alias for production serving.                                                                                                                                                                                                                                                                     | MLOps, AI                | 2026-11-25         |
| 4   | **Serving API**        | Build the API with FastAPI and package it in Docker. Load the model from MLflow Model Registry through the `@champion` alias. Support `/predict`, `/health`, and `/docs`.                                                                                                                                                                                                                                                                                               | MLOps, AI                | 2026-11-21         |
| 5   | **Monitoring Metrics** | Set up Python OpenTelemetry SDK → OTel Collector → Prometheus → Grafana. The first test metric is the `prediction_error` histogram. The Grafana dashboard calculates rolling 1-minute MAE using PromQL.                                                                                                                                                                                                                                                                    | MLOps, AI, Data Pipeline | 2026-11-21         |
| 6   | **Drift Event**        | Pending - Sprint 2 *(ADWIN and DDM have only been tested in the Elec2 notebook; the event schema has not yet been agreed.)*                                                                                                                                                                                                                                                                                                                                                   | AI, MLOps                | Pending - Sprint 2 |
| 7   | **Retraining Policy, Lifecycle & Compensation** | Weekly scheduled retraining (every 7 days) and drift-triggered retraining (`trigger_retraining = true`) with a 24-hour retraining cooldown (independent of the 30-minute rollback cooldown). Two-tier promotion gate: Tier 1 requires candidate MAE and RMSE both lower than Persistence; Tier 2 requires MAE >= 2% lower than `@champion`, RMSE <= 1% higher, serving latency <= 500 ms, and valid schema. Tracks `@previous_champion`, applies `rollback_rejected=true`/`rollback_reason`/`rollback_at` tags on quality/latency rollbacks, and enforces Promotion Compensation (§6.3.1) on Serving reload failures/version mismatches. | MLOps, AI, Data Pipeline | 2026-12-01 |

### Outstanding Issues

| No. | Issue                                                                                                                                                                                                 | Responsible team(s) | Deadline                                                               |
| :-- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------ | :--------------------------------------------------------------------- |
| 1   | Agree on extended Feature Table features (the `pm25_lag_*` columns, `rainfall`, and derived `hour` / `weekday` fields), as well as missing-value and outlier handling policies for the model. | Data Pipeline & AI  | Resolved (15 core columns + 8 base columns standardized on 2026-11-21) |
| 2   | Finalize the official Request/Response schema for the PM2.5 Serving API, replacing the current dummy Breast Cancer schema.                                                                            | MLOps & AI          | Resolved (Implemented in serving/main.py on 2026-11-21)                |
| 3   | Finalize the Drift Event schema over the Message Queue (Kafka/Redpanda) and the conditions for triggering automated retraining.                                                                       | AI & MLOps          | Pending - Sprint 2                                                     |
| 4   | Finalize Fast Path monitoring/alerting thresholds (§5.1, §5.3) after experimental validation.                                                                                                          | AI & MLOps          | Proposed — Pending validation                                          |

---

### Final Approval

| Team                    | Representative                       | Approval | Approval date |
| :---------------------- | :----------------------------------- | :------- | :------------ |
| **Data Pipeline** | Nguyễn Quốc Tường (`@ngynqt`)  | [x]      | 2026-11-21    |
| **AI**            | Võ Trần Khiêm (`@KhiemVoTran`)  | [x]      | 2026-11-22    |
| **MLOps**         | Minh Nguyệt (`@MinhNguyetDuckoo`) | [x]      | 2026-11-21    |

**Final status:** ☑ Draft  ☐ Approved (this revision is pending review)
**GitHub PR:** #20, #28, #29
**Contract completion date:** 2026-11-21
