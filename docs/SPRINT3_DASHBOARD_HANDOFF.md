# Sprint 3 dashboard data handoff

This document covers the November 2015 RC2 dashboards and the January 2016 Policy Replay Comparison. Cloud credentials stay in local `.env` as `SHARED_S3_*`; do not copy them into commands, files or Git. The January file is a protocol-based reproduction, not the missing original export.

## RC2 November 2015 — full package restore

Bucket: `nhom4-data`. Prefix: `reports/update_policies/v1.1.0-rc.2/`. The root manifest has 53 entries plus `SHA256SUMS`; manifest SHA256 is `27b22fc02dc4059ff0f63a0a1f0a4ab0f76c6e300ff71cbdf310372e8415100c`. There are 48 R2 objects and five Git payloads. All 54 files were restored to `models/reports/update_policies/v1.1.0-rc.2/` and verified. `.gitignore` excludes the large payloads from Git staging.

From repository root, load the private `SHARED_S3_*` values in the shell, then restore every R2-backed manifest entry without replacing an existing local file:

```bash
set -euo pipefail
rc2_root=models/reports/update_policies/v1.1.0-rc.2
prefix=reports/update_policies/v1.1.0-rc.2/
while read -r expected relative; do
  case "$relative" in
    beijing/90d/evaluator/metrics_summary.csv|beijing/90d/run_metadata.json|beijing/365d/evaluator/metrics_summary.csv|beijing/365d/run_metadata.json|reproduce.py) continue ;;
  esac
  out="$rc2_root/$relative"
  if [[ -e "$out" ]]; then
    actual=$(sha256sum "$out" | cut -d' ' -f1)
    [[ "$actual" == "$expected" ]] || { echo "Checksum conflict: $relative" >&2; exit 1; }
  else
    mkdir -p "$(dirname "$out")"
    python -m scripts.shared_data pull "$prefix$relative" "$out"
  fi
done < "$rc2_root/SHA256SUMS"
(cd "$rc2_root" && sha256sum -c SHA256SUMS)
```

Do not add recovered CSVs/logs to Git. RC2 metric-only reproduction previously matched both windows exactly. No RC2 training is required.

## RC2 dashboard commands

The AI Policy Quality and Fit CPU dashboard uses the 90d and 365d RC2 sources. The policy-history builder reads pinned R2 inputs, validates them and refuses to replace an existing output. It produces 10,800 rows per window from 8,640 source rows by adding Persistence rows for three delays.

```bash
python -m scripts.build_rc2_persistence --window 90
python -m scripts.build_rc2_persistence --window 365
python -m scripts.import_ai_extended_history --input models/reports/update_policies/v1.1.0-rc.2/monitoring/extended_history_90d.csv --experiment-id nov2015_ai_rc2_90d --training-window-days 90 --dry-run
python -m scripts.import_ai_extended_history --input models/reports/update_policies/v1.1.0-rc.2/monitoring/extended_history_365d.csv --experiment-id nov2015_ai_rc2_365d --training-window-days 365 --dry-run
```

The builder and dry-run validators passed for both windows. A live policy-history or extended-history import changes the monitoring database; Phú should run it only in the dashboard environment and according to the monitoring contract. No production import was performed by this handoff.

## January 2016 Policy Replay Comparison

Owner-accepted reproduction prefix: `reports/update_policies/jan2016-policy-check-reproduction-20261227T153750Z/` in `nhom4-data`. The prefix contains 11 objects (1,612,867 bytes): the eight-file package and its `SHA256SUMS`, plus input and feature inventory sidecars and a sidecar manifest. Package SHA256SUMS SHA256: `6ea21e6fbaafd4de6f7d635373a6a7e0f29f7d7d650a2eb57577db1b11035ee0`; provenance manifest SHA256: `bf041f198204d1f6502dce928dc31549d94ed938022e7a8e1cb452f1819a925a`.

Restore all version objects to an empty destination and verify both manifests:

```bash
set -euo pipefail
jan_prefix=reports/update_policies/jan2016-policy-check-reproduction-20261227T153750Z/
jan_root=/path/to/new-empty/jan2016-policy-check-reproduction
mkdir -p "$jan_root"
python -m scripts.shared_data list "$jan_prefix" | while read -r size key; do
  relative=${key#"$jan_prefix"}
  out="$jan_root/$relative"
  mkdir -p "$(dirname "$out")"
  python -m scripts.shared_data pull "$key" "$out"
done
(cd "$jan_root" && sha256sum -c SHA256SUMS && (cd provenance && sha256sum -c SHA256SUMS))
```

The package passed strict history validation after clean R2 restore: 4,464 rows, 744 timestamps in each of six series, 7,942 common scored IDs. It is sourced from historical protocol commit `e0bfb82f65a1a3952ff8c012dc2c6dc4de25b180`; original January CSV/MLflow receipt remain missing. Do not label this reproduction as the original export.

The dashboard experiment ID is `jan2016_policy_check` (the package provenance identity is `jan2016_policy_check_reproduction`). After restoring and reviewing the package, the importer command is:

```bash
python -m scripts.import_policy_history --input "$jan_root/policy_history.csv" --experiment-id jan2016_policy_check
```

This command writes monitoring history to PostgreSQL; use it only in the intended dashboard environment. The dashboard contract expects 744 UTC ticks, two policies (`no_update`, `weekly`) and delays 0/24/72h (4,464 rows). The reproduction used one shared initial fit (24,992 training, 1,963 validation samples) and nine weekly fits (4 accepted, 5 rejected, 0 failed). Weekly CPU excludes the initial fit. Isolated import and both Grafana MAE/CPU query shapes passed.

## Sprint 3 / Quyên reference

The published K2 package remains `reports/update_policies/sprint3-final-k2-all12-20261226T134310Z/` (342 objects; 1,483,365 predictions; 60 runs, including 24 K2 and 36 compatible historical runs). Its root manifest SHA256 is `1ab7ae6fb971d20d0c0f9dbb1dc4d97f8b4042e696588e6cb26ecd28cfcfe4bb`. It was not modified. PR #89 owns the statistical evaluator; consumer acknowledgement remains pending.
