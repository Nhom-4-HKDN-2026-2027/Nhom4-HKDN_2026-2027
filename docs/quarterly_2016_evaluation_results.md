# 2016 Quarterly Evaluation Results (Beijing PM2.5 — 12 Stations)

- **Evaluator:** `evaluate.py` (10,000 station-level paired bootstrap resamples, seed `42`, `--stat-unit station`).
- **Contract:** `docs/CONTRACTS.md` §2.5.1 (4 half-open UTC quarters in 2016, 12 Beijing stations, mandatory 72h tail cutoff for `0h`, `24h`, `72h`, initial model trained strictly prior to each quarter start).
- **Common sample counts per quarter:** `2016_q1`: **24,785** | `2016_q2`: **24,319** | `2016_q3`: **24,629** | `2016_q4`: **25,158** (total **98,891** common Station-hour pairs across 60 runs = 5 policies × 3 delays × 4 quarters).
- **Sign convention:** `MAE gain vs. Pers.` = `Persistence MAE - Policy MAE` (positive = better than Persistence); `MAE gain vs. No update` = `No update MAE - Policy MAE` (positive = better than No update); `95% Bootstrap CI` is for `Policy MAE - No update MAE` (negative = policy lower error than No update).

## 1. Combined Four-Quarter Result Table (All Policies & Delays)

| Quarter | Delay | Policy | Samples | MAE | Pers. MAE | MAE gain vs. Pers. | MAE gain vs. No update | 95% Bootstrap CI (Policy − No update) | Wilcoxon p (Holm) | Assessment | Retrains | Total CPU (s) | MAE gain / CPU (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `2016_q1` | 0h | No update | 24,785 | 9.1050 | 9.5499 | +0.4449 | +0.0000 | — | — | baseline | 0 | 8.17 | +0.0000 |
| `2016_q1` | 0h | Weekly | 24,785 | 9.1342 | 9.5499 | +0.4157 | -0.0292 | [-0.0090, +0.0658] | 1.0000 | `not_significant` | 12 | 81.96 | -0.0004 |
| `2016_q1` | 0h | Drift-triggered | 24,785 | 9.1050 | 9.5499 | +0.4449 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 13.78 | +0.0000 |
| `2016_q1` | 0h | Periodic + drift | 24,785 | 9.1342 | 9.5499 | +0.4157 | -0.0292 | [-0.0088, +0.0667] | 1.0000 | `not_significant` | 13 | 86.13 | -0.0003 |
| `2016_q1` | 0h | Error-threshold | 24,785 | 9.1180 | 9.5499 | +0.4319 | -0.0130 | [-0.0325, +0.0561] | 1.0000 | `not_significant` | 7 | 51.49 | -0.0003 |
| `2016_q1` | 24h | No update | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | — | — | baseline | 0 | 7.23 | +0.0000 |
| `2016_q1` | 24h | Weekly | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0001 | [-0.0277, +0.0265] | 1.0000 | `not_significant` | 12 | 81.95 | +0.0000 |
| `2016_q1` | 24h | Drift-triggered | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 12.59 | +0.0000 |
| `2016_q1` | 24h | Periodic + drift | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0001 | [-0.0283, +0.0261] | 1.0000 | `not_significant` | 13 | 88.11 | +0.0000 |
| `2016_q1` | 24h | Error-threshold | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 6 | 46.04 | +0.0000 |
| `2016_q1` | 72h | No update | 24,785 | 9.1098 | 9.5499 | +0.4401 | +0.0000 | — | — | baseline | 0 | 6.43 | +0.0000 |
| `2016_q1` | 72h | Weekly | 24,785 | 9.1351 | 9.5499 | +0.4148 | -0.0253 | [-0.0124, +0.0657] | 1.0000 | `not_significant` | 12 | 81.96 | -0.0003 |
| `2016_q1` | 72h | Drift-triggered | 24,785 | 9.1487 | 9.5499 | +0.4012 | -0.0390 | [+0.0075, +0.0750] | 0.4702 | `not_significant` | 1 | 12.06 | -0.0032 |
| `2016_q1` | 72h | Periodic + drift | 24,785 | 9.1351 | 9.5499 | +0.4148 | -0.0253 | [-0.0134, +0.0656] | 1.0000 | `not_significant` | 13 | 88.12 | -0.0003 |
| `2016_q1` | 72h | Error-threshold | 24,785 | 9.1125 | 9.5499 | +0.4374 | -0.0027 | [-0.0412, +0.0497] | 1.0000 | `not_significant` | 7 | 52.04 | -0.0001 |
| `2016_q2` | 0h | No update | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | — | — | baseline | 0 | 8.22 | +0.0000 |
| `2016_q2` | 0h | Weekly | 24,319 | 9.0184 | 9.3686 | +0.3502 | +0.0359 | [-0.0638, -0.0052] | 0.4248 | `not_significant` | 12 | 83.96 | +0.0004 |
| `2016_q2` | 0h | Drift-triggered | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.70 | +0.0000 |
| `2016_q2` | 0h | Periodic + drift | 24,319 | 9.0184 | 9.3686 | +0.3502 | +0.0359 | [-0.0645, -0.0055] | 0.4248 | `not_significant` | 12 | 82.91 | +0.0004 |
| `2016_q2` | 0h | Error-threshold | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 5 | 41.66 | +0.0000 |
| `2016_q2` | 24h | No update | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | — | — | baseline | 0 | 6.65 | +0.0000 |
| `2016_q2` | 24h | Weekly | 24,319 | 9.0277 | 9.3686 | +0.3409 | +0.0256 | [-0.0413, -0.0095] | 0.0928 | `not_significant` | 12 | 83.25 | +0.0003 |
| `2016_q2` | 24h | Drift-triggered | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.48 | +0.0000 |
| `2016_q2` | 24h | Periodic + drift | 24,319 | 9.0277 | 9.3686 | +0.3409 | +0.0256 | [-0.0413, -0.0095] | 0.0928 | `not_significant` | 12 | 83.18 | +0.0003 |
| `2016_q2` | 24h | Error-threshold | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 3 | 26.11 | +0.0000 |
| `2016_q2` | 72h | No update | 24,319 | 9.0590 | 9.3686 | +0.3096 | +0.0000 | — | — | baseline | 0 | 6.26 | +0.0000 |
| `2016_q2` | 72h | Weekly | 24,319 | 9.0205 | 9.3686 | +0.3480 | +0.0385 | [-0.0560, -0.0210] | 0.0146 | `significant_but_tiny (<0.25 MAE)` | 12 | 83.18 | +0.0005 |
| `2016_q2` | 72h | Drift-triggered | 24,319 | 9.0590 | 9.3686 | +0.3096 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 7.04 | +0.0000 |
| `2016_q2` | 72h | Periodic + drift | 24,319 | 9.0205 | 9.3686 | +0.3480 | +0.0385 | [-0.0562, -0.0210] | 0.0146 | `significant_but_tiny (<0.25 MAE)` | 12 | 83.63 | +0.0005 |
| `2016_q2` | 72h | Error-threshold | 24,319 | 9.0342 | 9.3686 | +0.3343 | +0.0248 | [-0.0490, -0.0001] | 0.5537 | `not_significant` | 3 | 25.92 | +0.0010 |
| `2016_q3` | 0h | No update | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | — | — | baseline | 0 | 8.26 | +0.0000 |
| `2016_q3` | 0h | Weekly | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.43 | +0.0000 |
| `2016_q3` | 0h | Drift-triggered | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.83 | +0.0000 |
| `2016_q3` | 0h | Periodic + drift | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 88.34 | +0.0000 |
| `2016_q3` | 0h | Error-threshold | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 3 | 27.88 | +0.0000 |
| `2016_q3` | 24h | No update | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | — | — | baseline | 0 | 6.57 | +0.0000 |
| `2016_q3` | 24h | Weekly | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 86.98 | +0.0000 |
| `2016_q3` | 24h | Drift-triggered | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.24 | +0.0000 |
| `2016_q3` | 24h | Periodic + drift | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.28 | +0.0000 |
| `2016_q3` | 24h | Error-threshold | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 12.06 | +0.0000 |
| `2016_q3` | 72h | No update | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | — | — | baseline | 0 | 6.36 | +0.0000 |
| `2016_q3` | 72h | Weekly | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 85.32 | +0.0000 |
| `2016_q3` | 72h | Drift-triggered | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.89 | +0.0000 |
| `2016_q3` | 72h | Periodic + drift | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.60 | +0.0000 |
| `2016_q3` | 72h | Error-threshold | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 12.80 | +0.0000 |
| `2016_q4` | 0h | No update | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | — | — | baseline | 0 | 8.13 | +0.0000 |
| `2016_q4` | 0h | Weekly | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.20 | +0.0000 |
| `2016_q4` | 0h | Drift-triggered | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.27 | +0.0000 |
| `2016_q4` | 0h | Periodic + drift | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.68 | +0.0000 |
| `2016_q4` | 0h | Error-threshold | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 11 | 79.10 | +0.0000 |
| `2016_q4` | 24h | No update | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | — | — | baseline | 0 | 6.25 | +0.0000 |
| `2016_q4` | 24h | Weekly | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 87.37 | +0.0000 |
| `2016_q4` | 24h | Drift-triggered | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.75 | +0.0000 |
| `2016_q4` | 24h | Periodic + drift | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 91.48 | +0.0000 |
| `2016_q4` | 24h | Error-threshold | 25,158 | 10.9857 | 11.7761 | +0.7904 | -0.0409 | [+0.0001, +0.0854] | 1.0000 | `not_significant` | 11 | 73.67 | -0.0006 |
| `2016_q4` | 72h | No update | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | — | — | baseline | 0 | 6.96 | +0.0000 |
| `2016_q4` | 72h | Weekly | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.09 | +0.0000 |
| `2016_q4` | 72h | Drift-triggered | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 6.72 | +0.0000 |
| `2016_q4` | 72h | Periodic + drift | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 89.85 | +0.0000 |
| `2016_q4` | 72h | Error-threshold | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 9 | 60.34 | +0.0000 |

## 2. Friedman Omnibus Test Summary (Station-Level MAE, n = 12 Stations)

| Quarter | Delay | Policies | Friedman χ² | p-value | Significant (p < 0.05) | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `2016_q1` | 0h | 5 | 10.0000 | 0.0404 | Yes | `ok` |
| `2016_q1` | 24h | 5 | 1.3333 | 0.8557 | No | `ok` |
| `2016_q1` | 72h | 5 | 5.3333 | 0.2548 | No | `ok` |
| `2016_q2` | 0h | 5 | 5.3333 | 0.2548 | No | `ok` |
| `2016_q2` | 24h | 5 | 21.3333 | 0.0003 | Yes | `ok` |
| `2016_q2` | 72h | 5 | 21.3333 | 0.0003 | Yes | `ok` |
| `2016_q3` | 0h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q3` | 24h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q3` | 72h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q4` | 0h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q4` | 24h | 5 | 12.0000 | 0.0174 | Yes | `ok` |
| `2016_q4` | 72h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |

## 3. Key Findings Across All Four Quarters

1. **Consistent gain over Persistence:** Every policy outperforms the Persistence baseline across all four quarters (`+0.275` to `+0.873 µg/m³` MAE gain, largest during winter haze in Q4 and Q1).
2. **Negligible gain from frequent retraining vs. `No update`:** Across all 48 non-baseline policy×delay×quarter cells, only **2 cells** (`2016_q2` at `72h`: `Weekly` and `Periodic + drift`) reach Holm-adjusted statistical significance (`p_Holm = 0.0146`), and their improvement is **`+0.0385 µg/m³`** (95% CI `[-0.0560, -0.0210]`), explicitly flagged as `significant_but_tiny (<0.25 MAE)`.
3. **Compute waste from rejected retrains:** Counting rejected retrain attempts, `Weekly` and `Periodic + drift` spend **82–91s CPU per quarter** (vs. **6.2–8.3s** for `No update`) — yielding **`-0.0004` to `+0.0005` MAE gain per CPU second** (and `0.0000` across all of Q3 and Q4 where every scheduled retrain was rejected by acceptance gates).

## 4. Limitations & Caveats (Hạn chế)

1. **Provisional drift-based results (1-station sentinel vs. 12-station drift events):** The `Drift-triggered` (and the drift component of `Periodic + drift`) rows in this table use the earlier **single-station sentinel** drift events (`beijing_Aotizhongxin` only, as recorded in `run_metadata.json`), not yet the updated **12-station drift events** from Khiêm. Conclusions regarding drift-based policies are therefore **provisional** and will be re-run once the 12-station drift events are available.
2. **Two false-positive promotions that degraded quarterly MAE (1-week validation gate limitation):** Because the acceptance gate evaluates candidate models on only a **1-week validation window**, two promoted candidates passed the short gate yet degraded full-quarter MAE relative to `No update` (both with 95% station-level bootstrap CIs strictly above `0`, i.e., higher error than `No update`):
   - **`2016_q1`, 72h, `Drift-triggered`:** MAE `9.1487` vs. `No update` `9.1098` (**worse by `+0.0390 µg/m³`**, 95% bootstrap CI `[+0.0075, +0.0750]`, `mae_gain_vs_no_update = -0.0390`).
   - **`2016_q4`, 24h, `Error-threshold`:** MAE `10.9857` vs. `No update` `10.9448` (**worse by `+0.0409 µg/m³`**, 95% bootstrap CI `[+0.0001, +0.0854]`, `mae_gain_vs_no_update = -0.0409`).
3. **Upstream data dependency:** This table is generated from Nghĩa's quarterly policy handoff (PR `#88`); PR `#89` should be merged after `#88` and refreshed if the 12-station drift events trigger updated runs before the 25/12 freeze.
