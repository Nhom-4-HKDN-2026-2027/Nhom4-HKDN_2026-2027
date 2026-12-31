# Final Cross-Dataset Evaluation Summary — Beijing PM2.5 & Elec2

- **Unified evaluator:** `evaluate.py` (common-sample intersection, Persistence baseline, 10,000 paired block-level bootstrap resamples with `seed = 42`, Friedman omnibus + Holm-adjusted Wilcoxon pairwise tests, and `mae_gain_per_cpu_second` including rejected retrains).
- **Datasets evaluated with one method:**
  - **Beijing PM2.5 (`2016_q1`–`2016_q4`, `sprint3-final-k2-all12-20261226`):** 12 stations (`n = 12` station blocks) with official 12-station drift events, 5 policies × 3 label delays (`0h`, `24h`, `72h`) × 4 quarters = **60 runs**, **98,891** common Station-hours (`docs/quarterly_2016_evaluation_results.md`).
  - **Elec2 (`v1.1.0-rc.1`, `delayed_7712`):** Re-scored directly from the pre-existing `v1.1.0-rc.1` prediction artifacts (`models/reports/update_policies/v1.1.0-rc.1/elec2/delayed_7712/`, not re-executed with current training code) — 7,712 common 30-min samples grouped into `n = 23` contiguous 7-day blocks (336 samples/block), 5 policies × 3 label delays (`0h`, `24h`, `72h`) = **15 runs** (`ADWIN 0.01` → `Drift-triggered`, `Hybrid` → `Periodic + drift`, `Threshold 0.2` → `Error-threshold`; on binary `{0,1}` labels, `MAE = 1 - Accuracy = Error Rate`).
- **Sign convention:** Positive `Gain vs. Pers.` / `Gain vs. No update` = **lower error (better)** than the baseline. `95% Bootstrap CI` is for `Policy Error - No update Error` (negative = policy lower error than `No update`).

## 1. Final Summary Table (Per Dataset & Policy)

> **Important note on Elec2 `0h` delay:** Because pooling all 3 Elec2 delays masks the `0h` regime, `Elec2` is reported separately below for **`0h` (all policies fail the Persistence baseline: `0.2142–0.2318` vs. `0.1368`)** and **`24h & 72h` delayed regimes (all policies beat Persistence)**.

| Dataset | Metric Unit | Policy | Runs | Mean Error | Gain vs. Pers. | Gain vs. No update | Total Retrains | Accepted Updates | Total CPU (s) | Mean MAE Gain / CPU (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Beijing PM2.5 (4Q 2016, 12-station drift) | µg/m³ MAE | **No update** | 12 | 9.0704 | +0.4754 | +0.0000 | 0 | 0 | 85.48 | +0.0000 |
| Beijing PM2.5 (4Q 2016, 12-station drift) | µg/m³ MAE | **Weekly** | 12 | 9.0666 | +0.4792 | +0.0038 | 150 | 8 | 1023.63 | +0.0000 |
| Beijing PM2.5 (4Q 2016, 12-station drift) | µg/m³ MAE | **Drift-triggered** | 12 | 9.0729 | +0.4728 | -0.0026 | 12 | 1 | 147.97 | -0.0001 |
| Beijing PM2.5 (4Q 2016, 12-station drift) | µg/m³ MAE | **Periodic + drift** | 12 | 9.0686 | +0.4771 | +0.0018 | 162 | 9 | 1030.81 | +0.0000 |
| Beijing PM2.5 (4Q 2016, 12-station drift) | µg/m³ MAE | **Error-threshold** | 12 | 9.0730 | +0.4727 | -0.0027 | 67 | 4 | 509.11 | +0.0000 |
| Elec2 (`v1.1.0-rc.1`, **0h — fails Pers.**) | 0–1 Error (MAE) | **No update** | 1 | 0.2142 | **-0.0774** | +0.0000 | 0 | 0 | 0.30 | +0.0000 |
| Elec2 (`v1.1.0-rc.1`, **0h — fails Pers.**) | 0–1 Error (MAE) | **Weekly** | 1 | 0.2318 | **-0.0950** | -0.0176 | 22 | 3 | 3.21 | -0.0055 |
| Elec2 (`v1.1.0-rc.1`, **0h — fails Pers.**) | 0–1 Error (MAE) | **Drift-triggered** | 1 | 0.2142 | **-0.0774** | +0.0000 | 17 | 0 | 2.46 | +0.0000 |
| Elec2 (`v1.1.0-rc.1`, **0h — fails Pers.**) | 0–1 Error (MAE) | **Periodic + drift** | 1 | 0.2318 | **-0.0950** | -0.0176 | 36 | 3 | 5.43 | -0.0032 |
| Elec2 (`v1.1.0-rc.1`, **0h — fails Pers.**) | 0–1 Error (MAE) | **Error-threshold** | 1 | 0.2142 | **-0.0774** | +0.0000 | 13 | 0 | 1.93 | +0.0000 |
| Elec2 (`v1.1.0-rc.1`, **24h & 72h delayed**) | 0–1 Error (MAE) | **No update** | 2 | 0.2203 | +0.1114 | +0.0000 | 0 | 0 | 0.66 | +0.0000 |
| Elec2 (`v1.1.0-rc.1`, **24h & 72h delayed**) | 0–1 Error (MAE) | **Weekly** | 2 | 0.2047 | +0.1270 | +0.0156 | 44 | 16 | 6.42 | +0.0049 |
| Elec2 (`v1.1.0-rc.1`, **24h & 72h delayed**) | 0–1 Error (MAE) | **Drift-triggered** | 2 | 0.2027 | +0.1290 | +0.0176 | 27 | 14 | 4.25 | +0.0100 |
| Elec2 (`v1.1.0-rc.1`, **24h & 72h delayed**) | 0–1 Error (MAE) | **Periodic + drift** | 2 | 0.2042 | +0.1276 | +0.0162 | 58 | 24 | 8.02 | +0.0043 |
| Elec2 (`v1.1.0-rc.1`, **24h & 72h delayed**) | 0–1 Error (MAE) | **Error-threshold** | 2 | 0.2098 | +0.1219 | +0.0105 | 21 | 13 | 3.20 | +0.0079 |

> **Overall conclusion (Kết luận chung):** Across both datasets (Beijing PM2.5 and Elec2), **weekly scheduled retraining (`Weekly` and `Periodic + drift`) consumes the most CPU seconds without delivering a clear accuracy advantage** over `No update` or lighter triggered policies (`Drift-triggered` / `Error-threshold`). *(Note: Elec2 is re-scored from `v1.1.0-rc.1` artifacts rather than re-run with current code, which remains a caveat when comparing directly against Beijing PM2.5.)*

## 2. Elec2 Detailed Results (5 Policies × 3 Delays, 7,712 Common Samples, 23 Weekly Blocks)

| Delay | Policy | Error (MAE) | Accuracy | Pers. Error | Gain vs. Pers. | Gain vs. No update | 95% Bootstrap CI (Policy − No update) | Wilcoxon p (Holm) | Retrains | Accepted | Total CPU (s) | MAE Gain / CPU (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0h | No update | 0.2142 | 0.7858 | 0.1368 | -0.0774 | +0.0000 | — | — | 0 | 0 | 0.30 | +0.0000 |
| 0h | Weekly | 0.2318 | 0.7682 | 0.1368 | -0.0950 | -0.0176 | [-0.0142, +0.0500] | 1.0000 | 22 | 3 | 3.21 | -0.0055 |
| 0h | Drift-triggered | 0.2142 | 0.7858 | 0.1368 | -0.0774 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | 17 | 0 | 2.46 | +0.0000 |
| 0h | Periodic + drift | 0.2318 | 0.7682 | 0.1368 | -0.0950 | -0.0176 | [-0.0128, +0.0496] | 1.0000 | 36 | 3 | 5.43 | -0.0032 |
| 0h | Error-threshold | 0.2142 | 0.7858 | 0.1368 | -0.0774 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | 13 | 0 | 1.93 | +0.0000 |
| 24h | No update | 0.2108 | 0.7892 | 0.3288 | +0.1180 | +0.0000 | — | — | 0 | 0 | 0.36 | +0.0000 |
| 24h | Weekly | 0.2051 | 0.7949 | 0.3288 | +0.1237 | +0.0057 | [-0.0315, +0.0265] | 1.0000 | 22 | 8 | 3.22 | +0.0018 |
| 24h | Drift-triggered | 0.2076 | 0.7924 | 0.3288 | +0.1212 | +0.0032 | [-0.0320, +0.0292] | 1.0000 | 15 | 8 | 2.54 | +0.0013 |
| 24h | Periodic + drift | 0.2064 | 0.7936 | 0.3288 | +0.1224 | +0.0044 | [-0.0317, +0.0275] | 1.0000 | 31 | 14 | 4.37 | +0.0010 |
| 24h | Error-threshold | 0.2110 | 0.7890 | 0.3288 | +0.1179 | -0.0001 | [-0.0264, +0.0310] | 1.0000 | 13 | 8 | 1.87 | -0.0001 |
| 72h | No update | 0.2298 | 0.7702 | 0.3345 | +0.1048 | +0.0000 | — | — | 0 | 0 | 0.30 | +0.0000 |
| 72h | Weekly | 0.2042 | 0.7958 | 0.3345 | +0.1303 | +0.0255 | [-0.0470, -0.0036] | 0.3367 | 22 | 8 | 3.20 | +0.0080 |
| 72h | Drift-triggered | 0.1977 | 0.8023 | 0.3345 | +0.1368 | +0.0320 | [-0.0577, -0.0074] | 0.3351 | 12 | 6 | 1.71 | +0.0187 |
| 72h | Periodic + drift | 0.2019 | 0.7981 | 0.3345 | +0.1327 | +0.0279 | [-0.0516, -0.0054] | 0.2976 | 27 | 10 | 3.65 | +0.0076 |
| 72h | Error-threshold | 0.2086 | 0.7914 | 0.3345 | +0.1259 | +0.0211 | [-0.0492, +0.0114] | 0.3887 | 8 | 5 | 1.33 | +0.0159 |

### Elec2 Friedman Omnibus Test (Weekly-Block Error Rate, n = 23 Blocks)

| Delay | Policies | Friedman χ² | p-value | Significant (p < 0.05) | Note |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0h | 5 | 1.8947 | 0.7551 | No | `ok` |
| 24h | 5 | 4.8900 | 0.2988 | No | `ok` |
| 72h | 5 | 8.9176 | 0.0632 | No | `ok` |

## 3. Cross-Dataset Synthesis & Practical Recommendation

1. **Beijing PM2.5 (365-day seasonal regression, 12-station drift):** All policies beat Persistence strongly (`+0.47` to `+0.48 µg/m³` mean MAE gain), but frequent retraining (`Weekly`: `1023.6s` CPU, `8/150` accepted; `Periodic + drift`: `1030.8s` CPU, `9/162` accepted) yields near-zero mean MAE gain (`+0.0018` to `+0.0038`) over `No update` (`85.48s` CPU). Even with 12-station drift events, `Drift-triggered` (`1/12` accepted, `148.0s` CPU) still suffered a false-positive promotion in Q1 72h (`+0.0309` MAE worse than `No update`), alongside `Error-threshold` in Q4 24h (`+0.0409` worse).
2. **Elec2 (`v1.1.0-rc.1` artifacts, concept-drift classification — directional trend, not statistically significant):**
   - **0h delay (fails Persistence baseline):** Every policy performs worse than Persistence (`0.2142–0.2318` vs. `0.1368`, i.e., `6–9.5%` lower accuracy), meaning no model meets the Tier 1 Persistence gate at `0h`; scheduled `Weekly` and `Periodic + drift` retrains also degrade accuracy relative to `No update` (`-1.76%`).
   - **24h & 72h delayed regimes:** All policies beat Persistence (`+0.1048` to `+0.1368`). At **72h delay**, `Drift-triggered (ADWIN 0.01)` shows the strongest directional improvement (`+0.0320` error reduction, `80.23%` vs. `77.02%` for `No update`, `1.71s` CPU, `+0.0187` MAE gain/CPU-s), followed by `Error-threshold (Threshold 0.2)` (`+0.0159` MAE gain/CPU-s). However, **Friedman omnibus tests are not statistically significant across all three delays (`0h: p = 0.7551`, `24h: p = 0.2988`, `72h: p = 0.0632`, and all Holm-adjusted Wilcoxon `p >= 0.2976`)**, so `"Drift-triggered performs best"` must be interpreted as a **directional trend only (not statistically significant)**.
   - **Artifact provenance:** Elec2 numbers are re-scored from the pre-existing `v1.1.0-rc.1` predictions (`models/reports/update_policies/v1.1.0-rc.1/elec2/delayed_7712/`) rather than re-running policy training with current code.
3. **Takeaway across both datasets:** Blind weekly retraining is consistently the least compute-efficient strategy on both datasets. Conservative drift- or error-triggered updates paired with a stronger multi-week acceptance gate (Sprint 4 Watchdog follow-up) offer the best accuracy-per-CPU trade-off (noting that the Elec2 drift advantage at `72h` is a directional trend and not statistically significant at `p < 0.05`).
