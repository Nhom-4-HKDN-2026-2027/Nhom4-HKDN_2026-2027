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

The paper does not separately examine label delays of 0/24/72 hours; κ is problem-dependent, and classification/query results cannot be directly converted into cost thresholds for PM2.5.

## 3. Research Gap and Project Direction

The two studies show that no single policy is optimal under all conditions. A relevant gap for this project is evaluating the effect of delayed labels on prediction error and the CPU cost of updates.

Quantitative PM2.5 experiments will use **Beijing Multi-Site Air Quality** with a **1-hour-ahead forecasting horizon**. Hanoi and Ho Chi Minh City will be used for demonstration only. ELEC2 is a separate classification branch, and its results will not be combined with PM2.5 regression.

The primary PM2.5 model is **LightGBM Regressor**, with **Persistence** as the mandatory baseline.

### 3.1. Methodological Note

ADWIN applied to an error stream requires labels to calculate errors and must not be described as an unsupervised detector. A detector based only on feature distributions indicates Data Drift; it does not independently confirm a decline in predictive performance.

## 4. Finalized Experimental Design (Sprint 1 & Sprint 2)

### 4.1. Final Experimental Design Matrix

| Factor | Configuration | Notes |
|---|---|---|
| Retraining policy (4) | (1) `No update`; (2) `Weekly` (every 7 days); (3) `Drift-triggered` (`ADWIN`, `delta=0.002`, `24h` cooldown); (4) `Periodic + drift` (Hybrid). | `ErrorThresholdPolicy` (`window_size=100`, `degradation_ratio=0.20`) is also implemented in `models/update_policies/policies.py` for threshold-based sensitivity checks aligned with `CONTRACTS.md` §6.2. |
| Label Delay (3) | `0 hour`, `24 hours`, `72 hours`. | The forecasting horizon is fixed at 1 hour ahead (`target_time = forecast_time + 1h`). Label delay is additional to the forecast horizon (`label_available_at = target_time + delay`). Errors and error-based triggers are evaluated only after labels become available. |
| Dataset (2) | Beijing Multi-Site Air Quality (12 stations); ELEC2. | - **Beijing:** PM2.5 1-hour-ahead regression using **LightGBM Regressor**, with **Persistence** as the mandatory simple baseline.<br>- **ELEC2:** separate classification PoC using **Previous-label Baseline** as the simple baseline for evaluating Model Update Policies.<br>- The two branches have separate models, evaluation metrics, and result reports. |
| Model and simple baseline | **Beijing:** `LightGBM Regressor`; simple baseline = **Persistence** ($\hat{y}_{t+1} = \text{PM2.5}_t$).<br>**ELEC2:** online classifier; simple baseline = **Previous-label Baseline**. | Persistence requires no model training and serves only as the forecast-quality benchmark (not as a CPU-cost competitor). Previous-label predicts the next label using the previously observed label (baseline accuracy: **85.7814%** on the full stream; **66.5%** on the causal delayed 7,712-sample stream). |
| Required CPU metric | `initial_train_cpu_seconds`, `retrain_cpu_seconds`, `total_cpu_seconds` (`initial + retrain`). | **Mandatory metric** measured via `time.process_time()`. Keep training/retraining CPU separate from full-loop `replay_cpu_seconds` and API wall-clock latency. |
| Random seed (1) | `42`. | Use the same seed and identical common prediction instances (`prediction_id` intersection) for paired comparisons. |
| Total runs | `4 × 3 × 2 × 1` = **24 runs**. | 12 runs for the Beijing PM2.5 regression branch + 12 runs for the ELEC2 classification branch. Baseline-only runs are reported separately and are not counted in the 24 adaptive-policy runs. |
| Comparison unit & statistical tests | **Primary unit:** per **Station** (`station_id`, `n = 12` Beijing stations aggregated from Station-hour predictions).<br>**Supplementary unit:** **Station-hour** `(station_id, target_time)`.<br>**Tests:** **Friedman omnibus test**, followed by **Wilcoxon signed-rank pairwise post-hoc tests** with **Holm–Bonferroni correction**. | Executed by `evaluate.py` across the 4 policies within each `(label_delay_hours, seed)` for `MAE` and `RMSE`. Aggregating Station-hours per station avoids violating independence due to hourly autocorrelation. |

### 4.1.1. Common Evaluation Window for the Three Label Delays (Aligned with `CONTRACTS.md` §2.5.1)

To ensure AI policy experiments (`models/update_policies/`, `evaluate.py`) and Monitoring/Replay snapshots (`retraining/`) score the exact same forecast instances across `0h`, `24h`, and `72h` label delays:

- **Development replay window:** `[2015-11-01T00:00:00Z, 2015-12-01T00:00:00Z)` (exclusive), yielding **7,556** common **Station-hour** predictions per run across all 12 Beijing stations after applying the 72-hour cutoff and supervised non-null filtering (`2015-11-01 00:00 UTC` to `2015-11-27 22:00 UTC` forecast timestamps).
- **Final experiment cutoff:** `dataset_end = 2017-02-28 15:00:00+00:00` (UTC), with latest eligible forecast timestamp `2017-02-25 15:00:00+00:00` (UTC).
- **72-hour tail exclusion rule (for all three delays):** A forecast is eligible **only if**:
  - `forecast_time <= dataset_end - 72 hours` (equivalently `target_time < end_utc - 72h` in `ingest/replay_simulator.py`), **and**
  - `label_available_time <= dataset_end`.
- **Common sample intersection:** Intersect eligible `prediction_id` values across every `(policy, label_delay_hours)` group within each seed (`42`) so all policies and delays are compared on the exact same Station-hour population.

### 4.1.2. Parameter Alignment with `CONTRACTS.md` Section 6.2 (Unified with Implementation)

| Parameter | `CONTRACTS.md` §6.2 | Unified Experimental Parameter (`models/update_policies/`) | Alignment / Explanation of Differences |
|---|---|---|---|
| Periodic retraining interval | Weekly (every **7 days**) | `interval_days = 7` | **Aligned.** |
| Drift-triggered cooldown | **24 hours** (independent of 30m rollback cooldown) | `cooldown_hours = 24` | **Aligned.** |
| Minimum training samples | **720** hourly records (~30 days) | `min_training_samples = 720` | **Aligned.** |
| Drift / degradation thresholds | `ADWIN`, `DDM`, or rolling MAE > 15–20% degradation | `ADWIN(delta=0.002)`, `DDM` (ELEC2), `ErrorThresholdPolicy(window_size=100, degradation_ratio=0.20)` | **Aligned** (`20%` degradation matches `>15–20%`). |
| Training dataset window | **90 days** of hourly data | Default `training_window_days = 90`; experimental branch `365` days (`v1.1.0-rc.1`) | **Explained difference:** With the 90-day window on Nov 2015 development data (~24.9k rows), all 49/49 retrain candidates failed Tier 1 (`gate1_baseline`) against Persistence (`MAE 10.42–10.49` vs `9.71`). Extending the window to `365` days enables LightGBM to pass Tier 1 (`MAE 9.455–9.564 < 9.707`) and reveals real policy differences; pending mentor sign-off for the final run. |
| Validation window | Recent chronological validation window | `validation_window_days = 7` (`min_validation_samples = 24` Beijing / `48` ELEC2) | **Aligned & specified** (`~1,900` station-hours per 7-day check). |
| Label delay | `1 hour` (operational production assumption) | `0h`, `24h`, `72h` (on top of 1h forecast horizon) | **Explained difference:** Operational serving assumes 1h delay; the experiment sweeps `0h/24h/72h` to quantify sensitivity to delayed labels. |

### 4.2. Experimental Procedure

1. Chronologically preprocess the Beijing Multi-Site dataset (`12` stations) via the official adapter and verify schema, target, features, and zero data leakage.
2. Train the initial model and generate 1-hour-ahead Station-hour predictions.
3. Simulate label availability for each delay setting (`0h`, `24h`, `72h`).
4. Calculate prediction errors and trigger drift/error detectors only after labels become available.
5. Apply the policy (`No update`, `Weekly`, `Drift-triggered`, `Periodic + drift`) and two-tier acceptance gates (`Tier 1`: beat Persistence; `Tier 2`: MAE improvement ≥2% and RMSE change ≤+1% vs champion) to retain or promote the model.
6. Record `initial_train_cpu_seconds`, `retrain_cpu_seconds`, `total_cpu_seconds`, `retrain_count`, and run `evaluate.py` to compute common-sample metrics and **Friedman + Wilcoxon pairwise** tests.

### 4.3. Required Metrics and Common Result Table Format

| Category | Metric / Measurement | Interpretation Conditions |
|---|---|---|
| Forecast quality (Beijing) | `mae`, `rmse`, `persistence_mae`, `persistence_rmse`, `mae_delta_vs_persistence`, `rmse_delta_vs_persistence` (µg/m³). | Computed on the exact intersected common Station-hour `prediction_id` set after the 72h tail cutoff. |
| Classification quality (ELEC2) | `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1_score`, `previous_label_accuracy`. | Reported separately from Beijing PM2.5 regression metrics. |
| Update cost (**Mandatory**) | `retrain_count`, `initial_train_cpu_seconds`, `retrain_cpu_seconds`, `total_cpu_seconds` (`initial + retrain`). | Measured via `time.process_time()`. Reported independently of Persistence (which has no training/retraining CPU). Separate from `replay_cpu_seconds`. |
| Statistical tests | Friedman (`statistic`, `p_value`, `significant_0_05`) and Wilcoxon pairwise (`p_value_raw`, `p_value_holm`, `significant_0_05_holm`). | Primary unit = `station` (`n = 12` stations); supplementary unit = `station_hour`. |

**Common Result Table Format (Standard Team Output from `evaluate.py`):**

1. **`metrics_by_run.csv` & `metrics_summary.csv` (Run-level & Policy × Delay summary):**
   ```text
   run_id, policy, label_delay_hours, seed, n_scored, mae, rmse, persistence_mae, persistence_rmse, retrain_count, initial_train_cpu_seconds, retrain_cpu_seconds, total_cpu_seconds, mae_delta_vs_persistence, rmse_delta_vs_persistence, common_prediction_count
   ```
   *(With single seed `42`, `metrics_summary.csv` reports descriptive values without standard deviation across seeds.)*
2. **`station_metrics.csv` (Per-station Station-hour aggregate, `n = 12` per run):**
   ```text
   run_id, policy, label_delay_hours, seed, station_id, n_station_hours, mae, rmse, persistence_mae, persistence_rmse
   ```
3. **`statistical_tests_friedman.csv` & `statistical_tests_wilcoxon.csv`:**
   - Friedman: `unit, label_delay_hours, seed, metric, n_policies, n_blocks, statistic, p_value, significant_0_05, note`
   - Wilcoxon: `unit, label_delay_hours, seed, metric, policy_a, policy_b, n_blocks, mean_a, mean_b, mean_diff_a_minus_b, statistic, p_value_raw, note, p_value_holm, significant_0_05_holm`

### 4.4. Statistical Analysis, Acceptance Criteria, and Example Run

Use identical common `prediction_id` instances across all policies and label-delay settings. Because the base matrix uses a single random seed (`42`), run-level metrics are reported descriptively (no cross-seed `std`), while inferential comparisons across the 4 policies within each delay setting use **paired Station-level aggregates** (`n = 12` stations derived from Station-hour predictions) via the **Friedman test** followed by **Holm-adjusted Wilcoxon signed-rank pairwise tests** (`evaluate.py`). Station-hour (`n = 7,556`) paired tests may be inspected alongside as supplementary sensitivity output, noting temporal autocorrelation.

**Acceptance Criteria (Beijing PM2.5 Regression Branch):**

These criteria apply exclusively to the Beijing PM2.5 regression branch (ELEC2 uses classification-appropriate acceptance checks):
- **Tier 1:** Candidate MAE and RMSE must both be lower than the Persistence baseline on the validation window.
- **Tier 2:** Candidate MAE must improve by at least `2%` relative to the current champion, and RMSE must increase by no more than `1%`.
- API `/predict` latency must be `<= 500 ms`; otherwise retain the current champion.

**Example Run (`evaluate.py` on Development Beijing Data):**

Command (full evaluation + Friedman/Wilcoxon tests from raw predictions/runs, or `--results-csv` directly on an existing `scored_predictions.csv` / `station_metrics.csv`):

```powershell
python evaluate.py `
  --predictions models/reports/update_policies/beijing/development_predictions.csv `
  --runs models/reports/update_policies/beijing/development_runs.csv `
  --cutoff 2015-12-01T00:00:00+00:00 `
  --output-dir evaluation_output

# Or run statistical tests directly from an existing result table:
python evaluate.py --results-csv evaluation_output/station_metrics.csv --stat-unit station --output-dir evaluation_output
```

Observed results on the **90-day baseline (`models/reports/update_policies/beijing/`, `7,556` common station-hours/run)** vs **365-day experimental improvement (`v1.1.0-rc.1/beijing/365d`, `7,556` common station-hours/run)**:

- **90-day baseline (`main`):** All 49/49 retrain candidates failed Tier 1 (`gate1_baseline`), keeping `v1` unchanged; thus all 4 policies produced identical MAE (`10.4872` at `0h`, `10.4326` at `24h`, `10.4237` at `72h` vs Persistence `9.7074`), Friedman `p = 1.0` (`all_policies_identical`), while CPU differed (`1.87–1.97s` for `No update` vs `9.50–17.68s` for retrain policies).
- **365-day experimental comparison (`v1.1.0-rc.1`, 12 runs):** All policies outperformed Persistence (`MAE 9.4552–9.6141` vs `9.7074`). At **Station level (`n = 12`)**:
  - `0h` delay: Friedman `chi^2 = 22.6667`, `p < 0.0001` (`MAE` & `RMSE`); Holm-adjusted Wilcoxon confirmed `Weekly` and `Periodic + drift` (`9.4596` station-mean MAE, `34.38s` / `55.68s` CPU) significantly improved over `No update` (`9.5543`, `p_holm = 0.0098`, `8.46s` CPU) and `Drift-triggered` (`9.5230`, `p_holm = 0.0088`, `39.92s` CPU).
  - `24h` delay: Friedman `p = 0.8013` (`MAE`); `72h` delay: Friedman `p = 0.0130` (`MAE`, `Drift-triggered` `9.5720` vs `No update` `9.6189`, `p_holm = 0.0967` over `n = 12` stations).

## 5. Conclusion

Identify the appropriate update policy by jointly balancing **forecast error (`MAE`, `RMSE` vs Persistence)**, **statistical significance across stations (Friedman + Holm-adjusted Wilcoxon)**, **retraining frequency**, and **measured process CPU cost (`total_cpu_seconds`)** under `0h`, `24h`, and `72h` delayed-label conditions.