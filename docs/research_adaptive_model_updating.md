# RESEARCH ON ADAPTIVE MACHINE LEARNING MODEL UPDATING IN AUTOMATED DATA PIPELINES

## RESEARCH SUMMARY AND EXPERIMENTAL DESIGN

## 1. Summary of Content and Scope

Data and input–output relationships may change over time (Data Drift/Concept Drift), degrading prediction quality. Updating too frequently increases computational costs, while updating too slowly allows inaccurate predictions to persist. This study compares retraining policies to balance prediction error, update frequency, latency, and resource usage.

**Label Delay** is the time between generating a prediction and the availability of its actual label. Supervised error can only be calculated once the corresponding label becomes available.

## 2. Overview of the Two Main Studies

### 2.1. When to Retrain… – Dasari (2026)

The study compares four options: no retraining, periodic retraining, triggering based on a rolling-error threshold, and ADWIN applied to the error stream.

Experiments use synthetic data, LUFlow, and LendingClub, covering sudden, gradual, and recurring drift, as well as training/deployment budgets and latency. Metrics include post-drift accuracy, number of updates, budget, detection delay, and false alarms. The old model continues serving predictions during training and deployment.

The study assumes immediate labels. Its results depend on the setup and learner used and cannot be directly assumed to apply to LightGBM for PM2.5 forecasting.

### 2.2. Cost-Effective Retraining… – Mahadevan & Mathioudakis (2024)

The study proposes CARA and its variants CARA-T, CARA-CT, and CARA-P, comparing them with NR, Markov, ADWIN, DDM, and Oracle.

Datasets include CovCon, Circle, Gauss (synthetic variants), Electricity, Airlines, and Covertype. Metrics include strategy cost/SCPE, query accuracy, and the number of retraining decisions. Retraining cost κ is expressed in the same units as model staleness cost to balance update benefits against costs.

CARA can maintain competitive query accuracy with fewer update decisions; CARA-P is useful for periodic data but may trigger unnecessary updates for non-periodic data.

The paper does not separately examine label delays of 1/24/72 hours; κ is problem-dependent, and classification/query results cannot be directly converted into cost thresholds for PM2.5.

## 3. Research Gap and Project Direction

The two studies show that no single policy is optimal under all conditions. A relevant gap for this project is evaluating the effect of delayed labels on prediction error and the CPU cost of updates.

Quantitative PM2.5 experiments will use **Beijing Multi-Site Air Quality** with a **1-hour-ahead forecasting horizon**. Hanoi and Ho Chi Minh City will be used for demonstration only. ELEC2 is a separate classification branch, and its results will not be combined with PM2.5 regression.

The primary PM2.5 model is **LightGBM Regressor**, with **Persistence** as the mandatory baseline.

### 3.1. Methodological Note

ADWIN applied to an error stream requires labels to calculate errors and must not be described as an unsupervised detector. A detector based only on feature distributions indicates Data Drift; it does not independently confirm a decline in predictive performance.

## 4. Proposed PM2.5 Experimental Design

### 4.1. Proposed Experimental Matrix

| Factor | Configuration | Notes |
|---|---|---|
| Retraining policy (5) | (1) No update; (2) every 7 days; (3) rolling-error threshold; (4) upon drift confirmation; (5) periodic + drift. | The error threshold, detector, and cooldown require specification. |
| Label Delay (3) | 1 hour, 24 hours, 72 hours. | 1 hour is the reference; errors and error-based triggers are considered only after labels become available. |
| Dataset (1) | Beijing Multi-Site Air Quality. | Time-ordered data; Vietnam datasets are for demonstration only; ELEC2 is separate. |
| Model | LightGBM Regressor; Persistence baseline. | No additional models unless approved. |
| Random seed (5) | 11, 22, 33, 42, 55. | Use the same seeds/data streams for paired comparisons. |
| Total runs | 5 × 3 × 1 × 5 = **75 runs**. | Do not add three drift types to the base matrix; controlled drift scenarios are an extension requiring approval. |


### 4.1.1. Common Evaluation Window for the Three Label Delays

The final timestamp available in the Beijing Multi-Site Air Quality dataset is
`2017-02-28 15:00:00+00:00` (UTC). To compare the 1-hour, 24-hour, and
72-hour label-delay settings on the same forecast sample, exclude the final
72 hours of forecast timestamps from **all three** settings.

- Dataset end / common label-availability cutoff: `2017-02-28 15:00:00+00:00`.
- Latest eligible forecast timestamp: `2017-02-25 15:00:00+00:00`.
- A forecast is eligible only if its `forecast_time` is at or before
  `2017-02-25 15:00:00+00:00` **and** its `label_available_time` is at or
  before `2017-02-28 15:00:00+00:00`.
- Apply these same limits to every policy, seed, and label-delay setting.
  Then intersect `prediction_id` values so each comparison uses the same
  forecast instances.

The 72-hour subtraction defines the forecast-time boundary. It must not be
subtracted a second time from the label-availability cutoff. The final
72-hour forecast tail is excluded from the 1-hour and 24-hour settings too,
even though their labels may already be available, to keep the comparison
fair.

### 4.2. Experimental Procedure

1. Chronologically preprocess the Beijing Multi-Site dataset and check the schema, target, features, and data leakage.
2. Train the initial model and generate 1-hour-ahead predictions.
3. Simulate label availability for each delay setting.
4. Calculate errors only after labels become available.
5. Apply the policy to retain or update the model.
6. Record prediction errors, update count, and CPU time for initial training and each retraining event.

### 4.3. Metrics and Resource Estimates

| Category | Metric / Measurement | Interpretation Conditions |
|---|---|---|
| Forecast quality | MAE, RMSE (µg/m³). | Calculate only when the corresponding actual label is available. |
| Drift detection | Detection Delay, False Alarm Rate, number of alerts. | Report accurately only when drift ground truth or controlled scenarios are available. |
| Update cost | Retraining Count; `model_retrain_duration_seconds`. | Measure CPU using `time.process_time()`; separate initial training from each retraining event. |
| Operations | `model_prediction_duration_seconds`; CPU/memory if collected. | Do not conflate training CPU time, wall-clock time, and API latency. |

**Baseline CPU estimate:** 75 initial training runs × 9.44 seconds/run ≈ 708 seconds (11 minutes 48 seconds), excluding additional retraining. If runtime and data size are comparable, total CPU ≈ (75 + N_retrain) × 9.44 seconds. Actual measurements are required.

### 4.4. Analysis and Proposed Criteria

Use paired comparisons on the same data/seeds. Apply a paired t-test if its assumptions are met; otherwise consider Wilcoxon. For three or more policies, use Friedman followed by pairwise post-hoc comparisons with Holm correction. With 5 seeds, report the mean, standard deviation, and effect size, and interpret results cautiously. Autocorrelated time points should not be treated as independent.

**Proposed criteria:**
- The initial model must achieve lower MAE than Persistence.
- The candidate must improve MAE by ≥2%.
- Its RMSE must increase by no more than 1%.
- API `/predict` latency must be ≤500 ms.
- Otherwise, retain the champion.

## 5. Conclusion

Identify the appropriate policy by balancing prediction error, detection capability (when ground truth is available), number of updates, and CPU cost under delayed-label conditions.
