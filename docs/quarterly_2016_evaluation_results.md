# 2016 Quarterly Evaluation Results (Beijing PM2.5 — 12 Stations)

- **Evaluator:** `evaluate.py` (10,000 station-level paired bootstrap resamples, seed `42`, `--stat-unit station`).
- **Contract:** `docs/CONTRACTS.md` §2.5.1 (4 half-open UTC quarters in 2016, 12 Beijing stations, mandatory 72h tail cutoff for `0h`, `24h`, `72h`, initial model trained strictly prior to each quarter start).
- **Data handoff:** `sprint3-final-k2-all12-20261226` (one global Beijing model, **all 12 stations** including 12-station drift events from Khiêm).
- **Common sample counts per quarter:** `2016_q1`: **24,785** | `2016_q2`: **24,319** | `2016_q3`: **24,629** | `2016_q4`: **25,158** (total **98,891** common Station-hour pairs across 60 runs = 5 policies × 3 delays × 4 quarters).
- **Sign convention:** `MAE gain vs. Pers.` = `Persistence MAE - Policy MAE` (positive = better than Persistence); `MAE gain vs. No update` = `No update MAE - Policy MAE` (positive = better than No update); `95% Bootstrap CI` is for `Policy MAE - No update MAE` (negative = policy lower error than No update).

## 1. Combined Four-Quarter Result Table (All Policies & Delays)

| Quarter | Delay | Policy | Samples | MAE | Pers. MAE | MAE gain vs. Pers. | MAE gain vs. No update | 95% Bootstrap CI (Policy − No update) | Wilcoxon p (Holm) | Assessment | Retrains | Accepted | Total CPU (s) | MAE gain / CPU (s) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `2016_q1` | 0h | No update | 24,785 | 9.1050 | 9.5499 | +0.4449 | +0.0000 | — | — | baseline | 0 | 0 | 8.17 | +0.0000 |
| `2016_q1` | 0h | Weekly | 24,785 | 9.1342 | 9.5499 | +0.4157 | -0.0292 | [-0.0090, +0.0658] | 1.0000 | `not_significant` | 12 | 1 | 81.96 | -0.0004 |
| `2016_q1` | 0h | Drift-triggered | 24,785 | 9.1050 | 9.5499 | +0.4449 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 2 | 0 | 19.32 | +0.0000 |
| `2016_q1` | 0h | Periodic + drift | 24,785 | 9.1342 | 9.5499 | +0.4157 | -0.0292 | [-0.0088, +0.0667] | 1.0000 | `not_significant` | 14 | 1 | 89.59 | -0.0003 |
| `2016_q1` | 0h | Error-threshold | 24,785 | 9.1180 | 9.5499 | +0.4319 | -0.0130 | [-0.0325, +0.0561] | 1.0000 | `not_significant` | 7 | 1 | 51.49 | -0.0003 |
| `2016_q1` | 24h | No update | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | — | — | baseline | 0 | 0 | 7.23 | +0.0000 |
| `2016_q1` | 24h | Weekly | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0001 | [-0.0277, +0.0265] | 1.0000 | `not_significant` | 12 | 2 | 81.95 | +0.0000 |
| `2016_q1` | 24h | Drift-triggered | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 2 | 0 | 18.03 | +0.0000 |
| `2016_q1` | 24h | Periodic + drift | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0001 | [-0.0283, +0.0261] | 1.0000 | `not_significant` | 14 | 2 | 89.57 | +0.0000 |
| `2016_q1` | 24h | Error-threshold | 24,785 | 9.1025 | 9.5499 | +0.4474 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 6 | 0 | 46.04 | +0.0000 |
| `2016_q1` | 72h | No update | 24,785 | 9.1098 | 9.5499 | +0.4401 | +0.0000 | — | — | baseline | 0 | 0 | 6.43 | +0.0000 |
| `2016_q1` | 72h | Weekly | 24,785 | 9.1351 | 9.5499 | +0.4148 | -0.0253 | [-0.0124, +0.0657] | 1.0000 | `not_significant` | 12 | 1 | 81.96 | -0.0003 |
| `2016_q1` | 72h | Drift-triggered | 24,785 | 9.1407 | 9.5499 | +0.4092 | -0.0309 | [+0.0013, +0.0663] | 0.9888 | `not_significant` | 2 | 1 | 17.84 | -0.0017 |
| `2016_q1` | 72h | Periodic + drift | 24,785 | 9.1351 | 9.5499 | +0.4148 | -0.0253 | [-0.0134, +0.0656] | 1.0000 | `not_significant` | 14 | 1 | 89.01 | -0.0003 |
| `2016_q1` | 72h | Error-threshold | 24,785 | 9.1125 | 9.5499 | +0.4374 | -0.0027 | [-0.0412, +0.0497] | 1.0000 | `not_significant` | 7 | 1 | 52.04 | -0.0001 |
| `2016_q2` | 0h | No update | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | — | — | baseline | 0 | 0 | 8.22 | +0.0000 |
| `2016_q2` | 0h | Weekly | 24,319 | 9.0184 | 9.3686 | +0.3502 | +0.0359 | [-0.0638, -0.0052] | 0.4248 | `not_significant` | 12 | 2 | 83.96 | +0.0004 |
| `2016_q2` | 0h | Drift-triggered | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 13.23 | +0.0000 |
| `2016_q2` | 0h | Periodic + drift | 24,319 | 9.0184 | 9.3686 | +0.3502 | +0.0359 | [-0.0645, -0.0055] | 0.4248 | `not_significant` | 13 | 2 | 82.58 | +0.0004 |
| `2016_q2` | 0h | Error-threshold | 24,319 | 9.0543 | 9.3686 | +0.3143 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 5 | 0 | 41.66 | +0.0000 |
| `2016_q2` | 24h | No update | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | — | — | baseline | 0 | 0 | 6.65 | +0.0000 |
| `2016_q2` | 24h | Weekly | 24,319 | 9.0277 | 9.3686 | +0.3409 | +0.0256 | [-0.0413, -0.0095] | 0.0928 | `not_significant` | 12 | 1 | 83.25 | +0.0003 |
| `2016_q2` | 24h | Drift-triggered | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 11.98 | +0.0000 |
| `2016_q2` | 24h | Periodic + drift | 24,319 | 9.0277 | 9.3686 | +0.3409 | +0.0256 | [-0.0413, -0.0095] | 0.0928 | `not_significant` | 13 | 1 | 83.40 | +0.0003 |
| `2016_q2` | 24h | Error-threshold | 24,319 | 9.0532 | 9.3686 | +0.3153 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 3 | 0 | 26.11 | +0.0000 |
| `2016_q2` | 72h | No update | 24,319 | 9.0590 | 9.3686 | +0.3096 | +0.0000 | — | — | baseline | 0 | 0 | 6.26 | +0.0000 |
| `2016_q2` | 72h | Weekly | 24,319 | 9.0205 | 9.3686 | +0.3480 | +0.0385 | [-0.0560, -0.0210] | 0.0146 | `significant_but_tiny (<0.25 MAE)` | 12 | 1 | 83.18 | +0.0005 |
| `2016_q2` | 72h | Drift-triggered | 24,319 | 9.0590 | 9.3686 | +0.3096 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 11.84 | +0.0000 |
| `2016_q2` | 72h | Periodic + drift | 24,319 | 9.0449 | 9.3686 | +0.3236 | +0.0141 | [-0.0340, +0.0066] | 1.0000 | `not_significant` | 13 | 2 | 82.99 | +0.0002 |
| `2016_q2` | 72h | Error-threshold | 24,319 | 9.0342 | 9.3686 | +0.3343 | +0.0248 | [-0.0490, -0.0001] | 0.6460 | `not_significant` | 3 | 1 | 25.92 | +0.0010 |
| `2016_q3` | 0h | No update | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | — | — | baseline | 0 | 0 | 8.26 | +0.0000 |
| `2016_q3` | 0h | Weekly | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 89.43 | +0.0000 |
| `2016_q3` | 0h | Drift-triggered | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 13.35 | +0.0000 |
| `2016_q3` | 0h | Periodic + drift | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 14 | 0 | 88.08 | +0.0000 |
| `2016_q3` | 0h | Error-threshold | 24,629 | 7.1531 | 7.4884 | +0.3353 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 3 | 0 | 27.88 | +0.0000 |
| `2016_q3` | 24h | No update | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | — | — | baseline | 0 | 0 | 6.57 | +0.0000 |
| `2016_q3` | 24h | Weekly | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 86.98 | +0.0000 |
| `2016_q3` | 24h | Drift-triggered | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 11.70 | +0.0000 |
| `2016_q3` | 24h | Periodic + drift | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 14 | 0 | 88.30 | +0.0000 |
| `2016_q3` | 24h | Error-threshold | 24,629 | 7.1955 | 7.4884 | +0.2928 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 12.06 | +0.0000 |
| `2016_q3` | 72h | No update | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | — | — | baseline | 0 | 0 | 6.36 | +0.0000 |
| `2016_q3` | 72h | Weekly | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 85.32 | +0.0000 |
| `2016_q3` | 72h | Drift-triggered | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 11.89 | +0.0000 |
| `2016_q3` | 72h | Periodic + drift | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 14 | 0 | 88.46 | +0.0000 |
| `2016_q3` | 72h | Error-threshold | 24,629 | 7.2129 | 7.4884 | +0.2754 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 1 | 0 | 12.80 | +0.0000 |
| `2016_q4` | 0h | No update | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | — | — | baseline | 0 | 0 | 8.13 | +0.0000 |
| `2016_q4` | 0h | Weekly | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 89.20 | +0.0000 |
| `2016_q4` | 0h | Drift-triggered | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 0 | 7.31 | +0.0000 |
| `2016_q4` | 0h | Periodic + drift | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 82.56 | +0.0000 |
| `2016_q4` | 0h | Error-threshold | 25,158 | 10.9508 | 11.7761 | +0.8254 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 11 | 0 | 79.10 | +0.0000 |
| `2016_q4` | 24h | No update | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | — | — | baseline | 0 | 0 | 6.25 | +0.0000 |
| `2016_q4` | 24h | Weekly | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 87.37 | +0.0000 |
| `2016_q4` | 24h | Drift-triggered | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 0 | 5.75 | +0.0000 |
| `2016_q4` | 24h | Periodic + drift | 25,158 | 10.9448 | 11.7761 | +0.8314 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 83.20 | +0.0000 |
| `2016_q4` | 24h | Error-threshold | 25,158 | 10.9857 | 11.7761 | +0.7904 | -0.0409 | [+0.0001, +0.0854] | 1.0000 | `not_significant` | 11 | 1 | 73.67 | -0.0006 |
| `2016_q4` | 72h | No update | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | — | — | baseline | 0 | 0 | 6.96 | +0.0000 |
| `2016_q4` | 72h | Weekly | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 89.09 | +0.0000 |
| `2016_q4` | 72h | Drift-triggered | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 0 | 0 | 5.74 | +0.0000 |
| `2016_q4` | 72h | Periodic + drift | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 13 | 0 | 83.07 | +0.0000 |
| `2016_q4` | 72h | Error-threshold | 25,158 | 10.9033 | 11.7761 | +0.8728 | +0.0000 | [-0.0000, -0.0000] | 1.0000 | `not_significant` | 9 | 0 | 60.34 | +0.0000 |

## 2. Friedman Omnibus Test Summary (Station-Level MAE, n = 12 Stations)

| Quarter | Delay | Policies | Friedman χ² | p-value | Significant (p < 0.05) | Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `2016_q1` | 0h | 5 | 10.0000 | 0.0404 | Yes | `ok` |
| `2016_q1` | 24h | 5 | 1.3333 | 0.8557 | No | `ok` |
| `2016_q1` | 72h | 5 | 5.1228 | 0.2749 | No | `ok` |
| `2016_q2` | 0h | 5 | 5.3333 | 0.2548 | No | `ok` |
| `2016_q2` | 24h | 5 | 21.3333 | 0.0003 | Yes | `ok` |
| `2016_q2` | 72h | 5 | 14.1754 | 0.0068 | Yes | `ok` |
| `2016_q3` | 0h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q3` | 24h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q3` | 72h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q4` | 0h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |
| `2016_q4` | 24h | 5 | 12.0000 | 0.0174 | Yes | `ok` |
| `2016_q4` | 72h | 5 | 0.0000 | 1.0000 | No | `all_policies_identical` |

## 3. Key Findings Across All Four Quarters

1. **Consistent gain over Persistence:** Every policy outperforms the Persistence baseline across all four quarters (`+0.275` to `+0.873 µg/m³` MAE gain, largest during winter haze in Q4 and Q1).
2. **Negligible gain from frequent retraining vs. `No update`:** Across all 48 non-baseline policy×delay×quarter cells with the full 12-station drift events, only **1 cell** (`2016_q2` at `72h`: `Weekly`) reaches Holm-adjusted statistical significance (`p_Holm = 0.0146`), and its improvement is **`+0.0385 µg/m³`** (95% CI `[-0.0560, -0.0210]`), explicitly flagged as `significant_but_tiny (<0.25 MAE)`.
3. **Compute waste from rejected retrains:** Counting rejected retrain attempts, `Weekly` and `Periodic + drift` spend **82–90s CPU per quarter** (vs. **6.2–8.3s** for `No update`) — yielding **`-0.0004` to `+0.0005` MAE gain per CPU second** (and `0.0000` across all of Q3 and Q4 where every scheduled retrain was rejected by acceptance gates).

## 4. Limitations & Caveats (Hạn chế)

1. **Updated to 12-station drift events:** Earlier draft tables used single-station (`beijing_Aotizhongxin`) drift events; this table has been refreshed with the official **12-station drift handoff** (`sprint3-final-k2-all12-20261226`). Even with 12-station drift triggers (`12` `Drift-triggered` attempts across the year vs. `3` previously), `11/12` drift-triggered retrains were rejected by the acceptance gate and did not improve quarterly MAE.
2. **Two false-positive promotions that degraded quarterly MAE (1-week validation gate limitation):** Because the acceptance gate evaluates candidate models on only a **1-week validation window**, two promoted candidates passed the short gate yet degraded full-quarter MAE relative to `No update` (both with 95% station-level bootstrap CIs strictly above `0`, i.e., higher error than `No update`):
   - **`2016_q1`, 72h, `Drift-triggered`:** MAE `9.1407` vs. `No update` `9.1098` (**worse by `+0.0309 µg/m³`**, 95% bootstrap CI `[+0.0013, +0.0663]`, `mae_gain_vs_no_update = -0.0309`).
   - **`2016_q4`, 24h, `Error-threshold`:** MAE `10.9857` vs. `No update` `10.9448` (**worse by `+0.0409 µg/m³`**, 95% bootstrap CI `[+0.0001, +0.0854]`, `mae_gain_vs_no_update = -0.0409`).
3. **Upstream data dependency:** Generated from Nghĩa's final 12-station quarterly handoff (`sprint3-final-k2-all12-20261226` / PR `#88`); PR `#89` should be merged right after `#88`.
