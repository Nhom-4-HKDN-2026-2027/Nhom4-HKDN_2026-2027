import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

REQUIRED_METRICS = ("mae", "rmse", "persistence_mae", "persistence_rmse")
HANDOFF_ARTIFACT_DIR = "handoff"
HANDOFF_INPUTS_FILE = "validation_inputs.parquet"
HANDOFF_PREDICTIONS_FILE = "validation_predictions.csv"
DEFAULT_PREVIOUS_ALIAS = "previous_champion"
# CỜ gắn metadata để đánh dấu rollback/rejected
TAG_ROLLBACK_REJECTED = "rollback_rejected"
TAG_PROMOTED_AT = "promoted_at"
TAG_PROMOTED_FROM = "promoted_from_version"
TAG_VERIFICATION_STATUS = "verification_status"


@dataclass
class VerificationResult:
    passed: bool
    promoted: bool = False
    dry_run: bool = False
    gate_failed: str | None = None
    candidate_version: str = "Candidate"
    candidate_run_id: str | None = None
    champion_version: str | None = None
    previous_champion_saved: str | None = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


# Định dạng đường dẫn
def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


# Định dạng timestamp
def format_timestamp(ts_ms: int | float | None) -> str:
    if not ts_ms:
        return "N/A"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# KIÊM TRA xem model version có bị gắn tag rollback_rejected=true hay không
def is_version_blacklisted(model_version: Any) -> bool:
    tags = getattr(model_version, "tags", None) or {}
    return str(tags.get(TAG_ROLLBACK_REJECTED, "")).lower() == "true"


def is_mlflow_not_found_error(exc: BaseException) -> bool:
    """Chỉ coi là chưa có model/alias khi MLflow trả về lỗi không tìm thấy (404/not found)."""
    if not isinstance(exc, MlflowException):
        return False

    error_code = str(getattr(exc, "error_code", "") or "")
    if error_code == "RESOURCE_DOES_NOT_EXIST":
        return True

    get_status = getattr(exc, "get_http_status_code", None)
    if callable(get_status) and get_status() == 404:
        return True

    # MLflow 3.x ném INVALID_PARAMETER_VALUE ("Registered model alias ... not found.")
    # khi model đã tồn tại nhưng chưa gán alias @champion.
    if error_code == "INVALID_PARAMETER_VALUE":
        msg = str(exc).lower()
        return "not found" in msg and ("alias" in msg or "registered model" in msg)

    return False


# Trích xuất 4 metrics bắt buộc từ MLflow Run; ném ValueError nếu thiếu
def extract_metrics(client: MlflowClient, run_id: str, label: str) -> dict[str, Any]:
    if not run_id:
        raise ValueError(f"Run ID rỗng cho {label}")
    run = client.get_run(run_id)
    metrics = run.data.metrics
    missing = [m for m in REQUIRED_METRICS if m not in metrics]
    if missing:
        raise ValueError(f"Thiếu metric bắt buộc ({label}) trong MLflow Run {run_id}: {missing}")
    return {
        "mae": float(metrics["mae"]),
        "rmse": float(metrics["rmse"]),
        "persistence_mae": float(metrics["persistence_mae"]),
        "persistence_rmse": float(metrics["persistence_rmse"]),
        "start_time_str": format_timestamp(run.info.start_time),
    }


def _has_handoff_artifacts(client: MlflowClient, run_id: str) -> bool:
    """Return True if candidate run logged handoff validation inputs and predictions."""
    list_artifacts = getattr(client, "list_artifacts", None)
    download_artifacts = getattr(client, "download_artifacts", None)
    if not callable(list_artifacts) or not callable(download_artifacts):
        return False
    try:
        items = list_artifacts(run_id, HANDOFF_ARTIFACT_DIR)
    except Exception:
        return False
    if not isinstance(items, (list, tuple)):
        return False
    paths = {getattr(item, "path", "") for item in items}
    return (
        f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_INPUTS_FILE}" in paths
        and f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_PREDICTIONS_FILE}" in paths
    )


def evaluate_champion_on_candidate_week(
    client: MlflowClient,
    model_name: str,
    candidate_run_id: str,
    champion_version: str | None = None,
    champion_alias: str = "champion",
    model_loader: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Re-score the current Champion model on the Candidate's exact validation week."""
    loader = model_loader or mlflow.pyfunc.load_model
    model_uri = (
        f"models:/{model_name}/{champion_version}"
        if champion_version
        else f"models:/{model_name}@{champion_alias}"
    )

    with tempfile.TemporaryDirectory(prefix="verify-champion-handoff-") as tmpdir:
        handoff_dir = Path(
            client.download_artifacts(candidate_run_id, HANDOFF_ARTIFACT_DIR, tmpdir)
        )
        inputs_path = handoff_dir / HANDOFF_INPUTS_FILE
        preds_path = handoff_dir / HANDOFF_PREDICTIONS_FILE
        if not inputs_path.exists() or not preds_path.exists():
            raise FileNotFoundError(
                f"Thiếu artifact handoff trong Run {candidate_run_id}: {handoff_dir}"
            )

        val_inputs = pd.read_parquet(inputs_path)
        val_eval = pd.read_csv(preds_path)

    if val_inputs.empty or val_eval.empty:
        raise ValueError(f"Dữ liệu handoff rỗng trong Run {candidate_run_id}.")
    if len(val_inputs) != len(val_eval):
        raise ValueError(
            f"Số dòng handoff không khớp ({len(val_inputs)} inputs vs {len(val_eval)} predictions)."
        )
    if "target" not in val_eval.columns:
        raise ValueError("Thiếu cột 'target' trong handoff/validation_predictions.csv.")

    actual = pd.to_numeric(val_eval["target"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(actual).all():
        raise ValueError("Cột 'target' trong handoff chứa giá trị không hữu hạn.")

    champion_model = loader(model_uri)
    predictions = np.asarray(champion_model.predict(val_inputs), dtype=float).reshape(-1)
    if len(predictions) != len(actual):
        raise ValueError(f"Số dự đoán Champion không khớp ({len(predictions)} vs {len(actual)}).")
    if not np.isfinite(predictions).all():
        raise ValueError("Champion trả dự đoán NaN hoặc vô cực trên tuần validation.")

    errors = predictions - actual
    mae = float(np.abs(errors).mean())
    rmse = float(np.sqrt(np.square(errors).mean()))

    window_str = "N/A"
    if "target_time" in val_eval.columns:
        window_str = f"{val_eval['target_time'].min()} -> {val_eval['target_time'].max()}"

    return {
        "mae": mae,
        "rmse": rmse,
        "validation_samples": int(len(actual)),
        "validation_window": window_str,
        "model_uri": model_uri,
        "evaluation_mode": "same_week_handoff",
    }


# đánh giá 2 lớp: Lớp 1 (Baseline Gate) và Lớp 2 (Champion Gate)
def evaluate_gates(
    cand_metrics: dict[str, Any],
    champion_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    g1_mae_pass = cand_metrics["mae"] < cand_metrics["persistence_mae"]
    g1_rmse_pass = cand_metrics["rmse"] < cand_metrics["persistence_rmse"]
    g1_pass = g1_mae_pass and g1_rmse_pass

    if not g1_pass:
        return {
            "g1_mae_pass": g1_mae_pass,
            "g1_rmse_pass": g1_rmse_pass,
            "g1_pass": False,
            "g2_evaluated": False,
            "g2_mae_pass": None,
            "g2_rmse_pass": None,
            "delta_mae_pct": None,
            "delta_rmse_pct": None,
            "all_pass": False,
            "gate_failed": "gate1_baseline",
        }

    if champion_metrics is None:
        return {
            "g1_mae_pass": True,
            "g1_rmse_pass": True,
            "g1_pass": True,
            "g2_evaluated": False,
            "g2_mae_pass": True,
            "g2_rmse_pass": True,
            "delta_mae_pct": None,
            "delta_rmse_pct": None,
            "all_pass": True,
            "gate_failed": None,
        }

    champ_mae = champion_metrics["mae"]
    champ_rmse = champion_metrics["rmse"]

    float_tol = 1e-9
    if champ_mae > 0:
        delta_mae_pct = ((champ_mae - cand_metrics["mae"]) / champ_mae) * 100.0
    else:
        delta_mae_pct = 0.0
    g2_mae_pass = delta_mae_pct >= 2.0 - float_tol

    if champ_rmse > 0:
        delta_rmse_pct = ((cand_metrics["rmse"] - champ_rmse) / champ_rmse) * 100.0
    else:
        delta_rmse_pct = 0.0
    g2_rmse_pass = cand_metrics["rmse"] <= champ_rmse * 1.01 + float_tol

    g2_pass = g2_mae_pass and g2_rmse_pass
    return {
        "g1_mae_pass": True,
        "g1_rmse_pass": True,
        "g1_pass": True,
        "g2_evaluated": True,
        "g2_mae_pass": g2_mae_pass,
        "g2_rmse_pass": g2_rmse_pass,
        "delta_mae_pct": delta_mae_pct,
        "delta_rmse_pct": delta_rmse_pct,
        "all_pass": g2_pass,
        "gate_failed": None if g2_pass else "gate2_champion",
    }


# đường dẫn mặc định của file Audit Log cho sự kiện thăng hạng Champion
def get_default_promotion_audit_file() -> Path:
    return Path(__file__).resolve().parent.parent / "logs" / "promotion_audit.jsonl"


# ghi nhận log kiểm toán thăng hạng Champion vào file JSONL
def record_promotion_audit(
    log_data: dict[str, Any],
    audit_file: Path | None = None,
) -> bool:
    target_file = audit_file or get_default_promotion_audit_file()
    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with open(target_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data, ensure_ascii=False) + "\n")
        print(f"[*] Đã ghi nhận Promotion Audit Log tại: {_display_path(target_file)}")
        return True
    except Exception as ex:
        print(f"[!] Cảnh báo: Không thể ghi promotion audit log: {ex}")
        return False


# lưu @previous_champion trước rồi mới gán @champion cho phiên bản mới
def promote_candidate_version(
    client: MlflowClient,
    model_name: str,
    candidate_version: str,
    champion_alias: str = "champion",
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS,
    current_champion_version: str | None = None,
    candidate_run_id: str | None = None,
    dry_run: bool = False,
    audit_file: Path | None = None,
) -> tuple[bool, str | None]:
    prev_saved: str | None = None
    should_save_previous = (
        current_champion_version is not None
        and current_champion_version != "None"
        and current_champion_version != candidate_version
    )

    if dry_run:
        if should_save_previous:
            prev_saved = current_champion_version
            print(
                f"[DRY-RUN] Sẽ lưu alias '@{previous_alias}' -> Version {current_champion_version}"
            )
        print(f"[DRY-RUN] Sẽ gán alias '@{champion_alias}' -> Version {candidate_version}")
        return False, prev_saved

    # Bước 1: Lưu lại Champion cũ sang @previous_champion (Last Known Good Version)
    if should_save_previous:
        client.set_registered_model_alias(
            name=model_name,
            alias=previous_alias,
            version=current_champion_version,
        )
        prev_saved = current_champion_version
        print(
            f"[*] Đã lưu Champion tiền nhiệm: Version {current_champion_version} "
            f"-> alias '@{previous_alias}'."
        )

    # Bước 2: Thăng hạng Candidate lên @champion
    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=candidate_version,
    )
    print(
        f"[★] ĐÃ THĂNG HẠNG THÀNH CÔNG: Model '{model_name}' Version {candidate_version} "
        f"đã được gán alias '@{champion_alias}' trong MLflow Model Registry."
    )

    # Bước 3: Gắn metadata tags phục vụ Bake Window và truy vết
    promoted_at = datetime.now(timezone.utc).isoformat()
    tags_to_set = {
        TAG_PROMOTED_AT: promoted_at,
        TAG_VERIFICATION_STATUS: "passed",
    }
    if prev_saved:
        tags_to_set[TAG_PROMOTED_FROM] = prev_saved

    for key, value in tags_to_set.items():
        try:
            client.set_model_version_tag(
                name=model_name,
                version=candidate_version,
                key=key,
                value=value,
            )
        except Exception as ex:
            print(f"[!] Cảnh báo: Không thể gắn tag '{key}' lên Version {candidate_version}: {ex}")

    # Bước 4: Ghi Audit Trail
    record_promotion_audit(
        {
            "timestamp": promoted_at,
            "event": "MODEL_PROMOTION",
            "model_name": model_name,
            "champion_alias": champion_alias,
            "previous_alias": previous_alias,
            "promoted_version": candidate_version,
            "previous_champion_version": prev_saved,
            "candidate_run_id": candidate_run_id,
        },
        audit_file=audit_file,
    )

    print("[*] Gợi ý: Hãy gửi 'POST /reload' đến API Serving để kích hoạt model mới tức thì.")
    return True, prev_saved


def verify_and_promote(
    client: MlflowClient,
    model_name: str,
    candidate_version: str | None = None,
    candidate_run_id: str | None = None,
    champion_alias: str = "champion",
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS,
    promote: bool = False,
    allow_rejected: bool = False,
    dry_run: bool = False,
    audit_file: Path | None = None,
    model_loader: Callable[[str], Any] | None = None,
    require_same_week: bool = True,
) -> VerificationResult:
    """Thực thi trọn gói quy trình kiểm chứng 2 lớp và (tùy chọn) thăng hạng."""
    print(f"[*] Kiểm chứng Model: {model_name}")

    # 1. Kiểm tra đầu vào bắt buộc
    if not candidate_version and not candidate_run_id:
        msg = (
            "Bạn phải chỉ định --candidate-version <version> "
            "hoặc --candidate-run-id <run_id> để kiểm chứng."
        )
        print(
            f"\n[!] LỖI BẮT BUỘC: {msg}\n"
            "    Hệ thống không tự ý chọn run mới nhất nhằm tránh nhầm lẫn với run nháp/lỗi.\n"
            "    Ví dụ:\n"
            "      python scripts/verify_champion.py --candidate-version 2 --promote\n"
            "      python scripts/verify_champion.py --candidate-run-id <run_id>\n"
        )
        return VerificationResult(passed=False, gate_failed="input_error", reason=msg)

    # 2. Lấy thông tin Champion hiện tại (chưa chấm Lớp 2 cho đến khi Candidate qua Lớp 1)
    champion_metrics: dict[str, Any] | None = None
    champion_ver_str: str | None = None
    champion_run_id: str | None = None
    champion_created_str = "N/A"
    has_active_champion = False

    try:
        champ_ver = client.get_model_version_by_alias(name=model_name, alias=champion_alias)
        has_active_champion = True
        champion_ver_str = str(champ_ver.version)
        champion_run_id = getattr(champ_ver, "run_id", None)
        champion_created_str = format_timestamp(champ_ver.creation_timestamp)
        print(
            f"[*] Champion hiện tại: Version {champion_ver_str} "
            f"(Tạo lúc: {champion_created_str}, Run ID: {champion_run_id or 'N/A'})"
        )
    except Exception as ex:
        if not is_mlflow_not_found_error(ex):
            msg = f"Lỗi kết nối/truy vấn MLflow khi kiểm tra @{champion_alias}: {ex}"
            print(f"[!] FAIL: {msg}")
            return VerificationResult(
                passed=False,
                gate_failed="champion_lookup_error",
                candidate_version=str(candidate_version) if candidate_version else "Candidate",
                candidate_run_id=candidate_run_id,
                reason=msg,
            )
        print(
            f"[!] Cảnh báo: Chưa tìm thấy model @{champion_alias} hiện tại ({ex}). "
            "Hệ thống sẽ chỉ kiểm chứng Lớp 1 (Baseline Gate) để khởi tạo mốc ban đầu."
        )

    # 3. Lấy thông tin Candidate
    resolved_run_id = candidate_run_id
    resolved_ver_str = str(candidate_version) if candidate_version else "Candidate"
    candidate_created_str = "N/A"
    cand_model_obj = None

    if candidate_version:
        try:
            cand_model_obj = client.get_model_version(
                name=model_name, version=str(candidate_version)
            )
            resolved_run_id = cand_model_obj.run_id
            candidate_created_str = format_timestamp(cand_model_obj.creation_timestamp)
            resolved_ver_str = str(cand_model_obj.version)
        except Exception as ex:
            msg = f"Không tìm thấy Model Version {candidate_version} cho '{model_name}': {ex}"
            print(f"[!] {msg}")
            return VerificationResult(
                passed=False,
                gate_failed="candidate_not_found",
                candidate_version=resolved_ver_str,
                champion_version=champion_ver_str,
                reason=msg,
            )
    elif resolved_run_id:
        try:
            all_vers = client.search_model_versions(f"name='{model_name}'")
            for ver in all_vers:
                if ver.run_id == resolved_run_id:
                    cand_model_obj = ver
                    resolved_ver_str = str(ver.version)
                    candidate_created_str = format_timestamp(ver.creation_timestamp)
                    break
        except Exception:
            pass

    # Guardrail: Chặn thăng hạng lại phiên bản từng bị auto-rollback đánh dấu lỗi
    if cand_model_obj is not None and is_version_blacklisted(cand_model_obj) and not allow_rejected:
        msg = (
            f"Candidate Version {resolved_ver_str} đang bị gắn tag "
            f"'{TAG_ROLLBACK_REJECTED}=true' từ lần rollback trước. "
            "Từ chối thăng hạng (dùng --allow-rejected nếu muốn ghi đè thủ công)."
        )
        print(f"[✗] CHẶN BỞI GUARDRAIL: {msg}")
        return VerificationResult(
            passed=False,
            gate_failed="blacklisted_version",
            candidate_version=resolved_ver_str,
            candidate_run_id=resolved_run_id,
            champion_version=champion_ver_str,
            reason=msg,
        )

    if not resolved_run_id:
        msg = (
            "Không tìm thấy Run ID của Candidate để kiểm chứng. "
            "Dùng --candidate-version hoặc --candidate-run-id."
        )
        print(f"[!] {msg}")
        return VerificationResult(
            passed=False,
            gate_failed="candidate_run_missing",
            candidate_version=resolved_ver_str,
            champion_version=champion_ver_str,
            reason=msg,
        )

    try:
        cand_metrics = extract_metrics(client, resolved_run_id, "Candidate")
    except ValueError as val_ex:
        print(f"[!] FAIL: {val_ex}")
        return VerificationResult(
            passed=False,
            gate_failed="candidate_metrics_missing",
            candidate_version=resolved_ver_str,
            candidate_run_id=resolved_run_id,
            champion_version=champion_ver_str,
            reason=str(val_ex),
        )

    if candidate_created_str == "N/A":
        candidate_created_str = cand_metrics["start_time_str"]

    # 4. Đánh giá Lớp 1 (Baseline Gate) trước khi tải/chấm Champion
    g1_res = evaluate_gates(cand_metrics, champion_metrics=None)
    champ_display = champion_ver_str or "None"
    is_registered_ver = bool(resolved_ver_str and resolved_ver_str != "Candidate")
    cand_header = (
        f"Version {resolved_ver_str:<6}"
        if is_registered_ver
        else f"Run {resolved_run_id[:8]} (chưa đăng ký)"
    )
    cand_short = (
        f"Version {resolved_ver_str}" if is_registered_ver else f"Run {resolved_run_id[:8]}"
    )

    print("\n" + "=" * 85)
    print(f"{'BẢNG KIỂM CHỨNG TIÊU CHÍ THĂNG HẠNG CHAMPION THEO THỜI GIAN':^85}")
    print("=" * 85)
    print(
        f"[*] Champion tiền nhiệm: Version {champ_display:<6} | Thời gian: {champion_created_str}"
    )
    print(f"[*] Candidate kế nhiệm : {cand_header} | Thời gian: {candidate_created_str}")
    print("-" * 85)
    print(
        f"{'Tiêu chuẩn kiểm chứng':<35} | {'Ngưỡng yêu cầu':<20} | {'Thực tế':<12} | {'Kết luận'}"
    )
    print("-" * 85)
    print("[*] ĐANG XÉT LỚP 1: So sánh Candidate với Persistence Baseline...")

    mae_op = "<" if g1_res["g1_mae_pass"] else ">="
    cand_mae_str = f"{cand_metrics['mae']:.2f} {mae_op} {cand_metrics['persistence_mae']:.2f}"
    g1_mae_res = "ĐẠT (PASS)" if g1_res["g1_mae_pass"] else "KHÔNG ĐẠT"
    print(
        f"{'1.1. Lớp 1: MAE < Persistence':<35} | {'Thấp hơn baseline':<20} | "
        f"{cand_mae_str:<12} | {g1_mae_res}"
    )

    rmse_op = "<" if g1_res["g1_rmse_pass"] else ">="
    cand_rmse_str = f"{cand_metrics['rmse']:.2f} {rmse_op} {cand_metrics['persistence_rmse']:.2f}"
    g1_rmse_res = "ĐẠT (PASS)" if g1_res["g1_rmse_pass"] else "KHÔNG ĐẠT"
    print(
        f"{'1.2. Lớp 1: RMSE < Persistence':<35} | {'Thấp hơn baseline':<20} | "
        f"{cand_rmse_str:<12} | {g1_rmse_res}"
    )

    if not g1_res["g1_pass"]:
        print("-" * 85)
        print(
            "[!] KẾT QUẢ LỚP 1 (Baseline Gate): THẤT BẠI!\n"
            "    -> Candidate không vượt qua được Persistence Baseline.\n"
            "    -> DỪNG KIỂM CHỨNG NGAY: Bỏ qua Lớp 2 theo nguyên tắc tuần tự."
        )
        print("=" * 85)
        print(
            f"[✗] KẾT LUẬN: Candidate ({cand_short}) BỊ TỪ CHỐI THĂNG HẠNG tại Lớp 1. "
            f"Giữ nguyên Champion hiện tại (Version {champ_display}).\n"
        )
        return VerificationResult(
            passed=False,
            gate_failed="gate1_baseline",
            candidate_version=resolved_ver_str,
            candidate_run_id=resolved_run_id,
            champion_version=champion_ver_str,
            reason="Candidate không vượt qua Persistence Baseline (Lớp 1).",
            details=g1_res,
        )

    print(
        f"{'--> Đánh giá Lớp 1 (Baseline Gate)':<35} | {'Đạt cả MAE & RMSE':<20} | "
        f"{'ĐÃ ĐẠT':<12} | CHUYỂN TIẾP XÉT LỚP 2"
    )
    print("-" * 85)
    print("[*] ĐANG XÉT LỚP 2: So sánh Candidate với Champion hiện tại...")

    # 4b. Chấm lại Champion trên chính tuần validation của Candidate (nếu có handoff/)
    if has_active_champion:
        if _has_handoff_artifacts(client, resolved_run_id):
            try:
                champion_metrics = evaluate_champion_on_candidate_week(
                    client=client,
                    model_name=model_name,
                    candidate_run_id=resolved_run_id,
                    champion_version=champion_ver_str,
                    champion_alias=champion_alias,
                    model_loader=model_loader,
                )
                print(
                    f"[*] Đã chấm lại Champion Version {champion_ver_str} trên cùng tuần validation "
                    f"({champion_metrics['validation_samples']} mẫu, "
                    f"{champion_metrics['validation_window']}): "
                    f"MAE={champion_metrics['mae']:.4f}, RMSE={champion_metrics['rmse']:.4f}"
                )
            except Exception as ex:
                msg = f"Không thể chấm lại Champion Version {champion_ver_str} trên tuần của Candidate: {ex}"
                print(f"[!] FAIL: {msg}")
                return VerificationResult(
                    passed=False,
                    gate_failed="champion_eval_failed",
                    candidate_version=resolved_ver_str,
                    candidate_run_id=resolved_run_id,
                    champion_version=champion_ver_str,
                    reason=msg,
                )
        elif require_same_week:
            msg = (
                f"Candidate Run {resolved_run_id} thiếu artifact handoff "
                f"({HANDOFF_ARTIFACT_DIR}/{HANDOFF_INPUTS_FILE} & {HANDOFF_PREDICTIONS_FILE}) "
                "nên không thể chấm lại Champion trên cùng tuần."
            )
            print(f"[!] FAIL: {msg}")
            return VerificationResult(
                passed=False,
                gate_failed="candidate_handoff_missing",
                candidate_version=resolved_ver_str,
                candidate_run_id=resolved_run_id,
                champion_version=champion_ver_str,
                reason=msg,
            )
        elif champion_run_id:
            print(
                f"[!] Cảnh báo: Candidate Run {resolved_run_id} chưa có handoff artifacts; "
                "tạm dùng metric đã lưu từ MLflow Run của Champion."
            )
            try:
                champion_metrics = extract_metrics(
                    client, champion_run_id, f"Champion @{champion_alias}"
                )
                champion_metrics["evaluation_mode"] = "stored_run_fallback"
            except ValueError as val_ex:
                print(f"[!] FAIL: {val_ex}")
                return VerificationResult(
                    passed=False,
                    gate_failed="champion_metrics_missing",
                    candidate_version=resolved_ver_str,
                    candidate_run_id=resolved_run_id,
                    champion_version=champion_ver_str,
                    reason=str(val_ex),
                )
        else:
            print(
                f"[!] Cảnh báo: Model @{champion_alias} Version {champion_ver_str} "
                "không có run_id liên kết và Candidate thiếu handoff artifacts. "
                "Hệ thống chỉ kiểm chứng Lớp 1 (Baseline Gate)."
            )

    eval_res = evaluate_gates(cand_metrics, champion_metrics)
    if champion_metrics is not None:
        eval_res["champion_evaluation_mode"] = champion_metrics.get(
            "evaluation_mode", "stored_run_fallback"
        )
        eval_res["champion_mae"] = champion_metrics["mae"]
        eval_res["champion_rmse"] = champion_metrics["rmse"]
        if "validation_window" in champion_metrics:
            eval_res["champion_validation_window"] = champion_metrics["validation_window"]
        if "validation_samples" in champion_metrics:
            eval_res["champion_validation_samples"] = champion_metrics["validation_samples"]

    if not eval_res["g2_evaluated"]:
        print(
            f"{'2. Lớp 2: So sánh với Champion':<35} | {'Khởi tạo mốc ban đầu':<20} | "
            f"{'N/A':<12} | ĐẠT (Khởi tạo)"
        )
    else:
        delta_mae_str = f"{eval_res['delta_mae_pct']:+.2f}%"
        g2_mae_res = "ĐẠT (PASS)" if eval_res["g2_mae_pass"] else "KHÔNG ĐẠT"
        print(
            f"{'2.1. Lớp 2: ΔMAE vs Champion':<35} | {'Giảm >= 2.0%':<20} | "
            f"{delta_mae_str:<12} | {g2_mae_res}"
        )

        delta_rmse_str = f"{eval_res['delta_rmse_pct']:+.2f}%"
        g2_rmse_res = "ĐẠT (PASS)" if eval_res["g2_rmse_pass"] else "KHÔNG ĐẠT"
        print(
            f"{'2.2. Lớp 2: ΔRMSE vs Champion':<35} | {'Tăng <= 1.0%':<20} | "
            f"{delta_rmse_str:<12} | {g2_rmse_res}"
        )

        if not eval_res["all_pass"]:
            print("-" * 85)
            print(
                "[!] KẾT QUẢ LỚP 2 (Champion Gate): THẤT BẠI!\n"
                "    -> Candidate không đạt biên độ cải thiện yêu cầu "
                "(cần: MAE giảm >= 2%, RMSE tăng <= 1%)."
            )
        else:
            print(
                f"{'--> Đánh giá Lớp 2 (Champion Gate)':<35} | {'Đạt biên độ cải tiến':<20} | "
                f"{'ĐÃ ĐẠT':<12} | ĐẠT TẤT CẢ TIÊU CHUẨN"
            )

    print("=" * 85)

    # 5. Kết luận & Thăng hạng
    if not eval_res["all_pass"]:
        print(
            f"[✗] KẾT LUẬN: Candidate ({cand_short}) KHÔNG ĐẠT tiêu chuẩn thăng hạng. "
            f"Giữ nguyên Champion hiện tại (Version {champ_display}).\n"
        )
        return VerificationResult(
            passed=False,
            gate_failed="gate2_champion",
            candidate_version=resolved_ver_str,
            candidate_run_id=resolved_run_id,
            champion_version=champion_ver_str,
            reason="Candidate không đạt biên độ cải thiện so với Champion (Lớp 2).",
            details=eval_res,
        )

    print(
        f"[✓] KẾT LUẬN: Candidate ({cand_short}) ĐẠT TOÀN BỘ TIÊU CHUẨN "
        f"ĐỂ THĂNG HẠNG @{champion_alias}!\n"
    )

    promoted = False
    prev_saved: str | None = None
    if promote:
        if resolved_ver_str and resolved_ver_str != "Candidate":
            try:
                promoted, prev_saved = promote_candidate_version(
                    client=client,
                    model_name=model_name,
                    candidate_version=resolved_ver_str,
                    champion_alias=champion_alias,
                    previous_alias=previous_alias,
                    current_champion_version=champion_ver_str,
                    candidate_run_id=resolved_run_id,
                    dry_run=dry_run,
                    audit_file=audit_file,
                )
            except Exception as ex:
                msg = f"Lỗi khi gán alias trên MLflow: {ex}"
                print(f"[!] {msg}")
                return VerificationResult(
                    passed=False,
                    gate_failed="promotion_error",
                    candidate_version=resolved_ver_str,
                    candidate_run_id=resolved_run_id,
                    champion_version=champion_ver_str,
                    reason=msg,
                    details=eval_res,
                )
        else:
            print(
                "[!] Lưu ý: Model Candidate chưa có Version số cụ thể trong Registry nên "
                "chưa thể gán alias tự động. Hãy đăng ký model version trước khi thăng hạng."
            )

    return VerificationResult(
        passed=True,
        promoted=promoted,
        dry_run=dry_run,
        candidate_version=resolved_ver_str,
        candidate_run_id=resolved_run_id,
        champion_version=champion_ver_str,
        previous_champion_saved=prev_saved,
        reason="Candidate đạt toàn bộ tiêu chuẩn kiểm chứng.",
        details=eval_res,
    )


def build_parser() -> argparse.ArgumentParser:
    """Khởi tạo CLI parser cho verify_champion.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Kiểm chứng thăng hạng Champion cho Model mới theo tiến trình thời gian "
            "và xét tuần tự từng lớp."
        )
    )
    parser.add_argument(
        "--candidate-version",
        type=str,
        default=os.getenv("CANDIDATE_VERSION"),
        help="Version của model candidate cần kiểm chứng",
    )
    parser.add_argument(
        "--candidate-run-id",
        type=str,
        default=os.getenv("CANDIDATE_RUN_ID"),
        help="Run ID của model candidate (nếu chưa gán version)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.getenv("MODEL_NAME", "pm25_forecasting"),
        help="Tên model trong MLflow Registry",
    )
    parser.add_argument(
        "--champion-alias",
        type=str,
        default=os.getenv("MODEL_ALIAS", "champion"),
        help="Alias của model Champion đang chạy (mặc định: 'champion')",
    )
    parser.add_argument(
        "--previous-alias",
        type=str,
        default=os.getenv("PREVIOUS_MODEL_ALIAS", DEFAULT_PREVIOUS_ALIAS),
        help=(
            "Alias dùng để lưu Champion tiền nhiệm trước khi thăng hạng "
            "(mặc định: 'previous_champion')"
        ),
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        default=os.getenv("AUTO_PROMOTE", "false").lower() in ("true", "1", "yes"),
        help="Tự động lưu @previous_champion và cập nhật @champion nếu đạt tiêu chuẩn",
    )
    parser.add_argument(
        "--allow-rejected",
        action="store_true",
        help="Cho phép kiểm chứng lại phiên bản đang gắn tag rollback_rejected=true",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm chứng và in kế hoạch thăng hạng, không ghi thay đổi lên MLflow",
    )
    parser.add_argument(
        "--require-same-week",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Bắt buộc Candidate run phải có handoff artifacts để chấm lại Champion trên "
            "cùng tuần validation (mặc định bật; dùng --no-require-same-week khi chạy tay "
            "nếu muốn fallback về metric cũ của Champion)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint CLI."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(env_path)

    parser = build_parser()
    args = parser.parse_args(argv)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    print(f"[*] Đang kết nối MLflow tại: {tracking_uri}...")

    client = MlflowClient(tracking_uri=tracking_uri)
    result = verify_and_promote(
        client=client,
        model_name=args.model_name,
        candidate_version=args.candidate_version,
        candidate_run_id=args.candidate_run_id,
        champion_alias=args.champion_alias,
        previous_alias=args.previous_alias,
        promote=args.promote,
        allow_rejected=args.allow_rejected,
        dry_run=args.dry_run,
        require_same_week=args.require_same_week,
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
