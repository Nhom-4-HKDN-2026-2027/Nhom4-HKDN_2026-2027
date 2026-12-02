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
| Retraining policy (4) | (1) No update; (2) every 7 days; (3) upon drift confirmation; (4) periodic + drift. | Detector, and cooldown require specification. |
| Label Delay (3) | 0 hour, 24 hours, 72 hours. | The forecasting horizon is fixed at 1 hour ahead. Label delay represents the time between generating a forecast and receiving its actual label. Errors and error-based triggers are considered only after labels become available. |
| Dataset (2) | Beijing Multi-Site Air Quality; ELEC2. | - Beijing: PM2.5 regression using LightGBM Regressor, with Persistence as the mandatory baseline.<br>- ELEC2: separate classification PoC using Previous-label Baseline as the reference baseline for evaluating the Model Update Policies.<br>- The two branches have separate models, evaluation metrics, and result reports. |
| Model and baseline | **Beijing:** LightGBM Regressor with Persistence as the mandatory baseline. **ELEC2:** Previous-label Baseline for the separate classification PoC. | Previous-label Baseline predicts the next label using the previously observed label. It serves as a reference baseline for evaluating the ELEC2 classification PoC, not as an additional classification model for the Beijing PM2.5 forecasting task. Its baseline-only evaluation is reported separately. The reported baseline accuracy is **85.7814%**. |
| Random seed (1) | 42. | Use the same seed and corresponding data streams for paired comparisons. |
| Total runs | 4 × 3 × 2 × 1 = **24 runs**. | The 24 runs represent adaptive-policy experiments across the two separate dataset branches. Each run is evaluated using its branch-specific model and metrics. Baseline-only evaluations are reported separately and are not counted as adaptive-policy runs. Do not add three drift types to the base matrix; controlled drift scenarios are an extension requiring approval. |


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
| ELEC2 classification quality | Accuracy, Precision, Recall, F1-score. | Report separately from Beijing PM2.5 regression metrics. |
| Drift detection | Detection Delay, False Alarm Rate, number of alerts. | Report accurately only when drift ground truth or controlled scenarios are available. |
| Update cost | Retraining Count; `model_retrain_duration_seconds`. | Record initial-training CPU time and each retraining event separately. Report total CPU seconds for every run, measured using `time.process_time()` | 
| Operations | `model_prediction_duration_seconds`; CPU/memory if collected. | Do not conflate training CPU time, wall-clock time, and API latency. |

**Baseline CPU estimate:** The previous estimate was based on 75 initial training runs and is no longer applicable to the revised 24-run experimental matrix. Re-measure the initial-training CPU time under the current configuration. Report actual CPU seconds rather than relying on the previous estimate.

### 4.4. Analysis and Proposed Criteria

Use the same evaluation instances for all policies and label-delay settings. Since the current experiment uses only one random seed (42), results should primarily be reported descriptively. Mean and standard deviation across independent seeds cannot be estimated from this configuration. Friedman and Wilcoxon tests require an appropriate set of independent, matched experimental units; autocorrelated time points must not be treated as independent observations. Any inferential statistical analysis should be conducted only after the unit of analysis and replication strategy have been agreed upon.

**Proposed Acceptance Criteria**

These acceptance criteria apply exclusively to the Beijing PM2.5 regression branch. ELEC2 is evaluated separately using classification-appropriate metrics and is not subject to these regression-specific thresholds.

- The initial model must achieve lower MAE than the Persistence baseline.
- The candidate model must improve MAE by at least 2% relative to the current champion.
- The candidate's RMSE must increase by no more than 1% relative to the current champion.
- API `/predict` latency must be ≤500 ms.
- If the candidate fails to meet the acceptance criteria, retain the current champion.

## 5. Conclusion

Identify the appropriate policy by balancing prediction error, detection capability (when ground truth is available), number of updates, and CPU cost under delayed-label conditions.
