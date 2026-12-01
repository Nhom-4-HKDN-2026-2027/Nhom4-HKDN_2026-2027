import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

REQUIRED_METRICS = ("mae", "rmse", "persistence_mae", "persistence_rmse")
DEFAULT_PREVIOUS_ALIAS = "previous_champion"
DEFAULT_SERVING_URL = "http://localhost:8000"
DEFAULT_SERVING_TIMEOUT = 10
DEFAULT_CIRCUIT_BREAKER_LIMIT = 2
# Cờ gắn metadata để đánh dấu rollback/rejected và promotion
TAG_ROLLBACK_REJECTED = "rollback_rejected"
TAG_PROMOTED_AT = "promoted_at"
TAG_PROMOTED_FROM = "promoted_from_version"
TAG_VERIFICATION_STATUS = "verification_status"

EVENT_MODEL_PROMOTION = "MODEL_PROMOTION"
EVENT_PROMOTION_COMPENSATION = "PROMOTION_COMPENSATION"


@dataclass
class CompensationResult:
    """Kết quả thực thi Promotion Compensation (§6.3.1 CONTRACTS.md)."""

    compensated: bool
    had_previous_champion: bool
    candidate_version: str
    restored_champion_version: str | None = None
    restored_previous_alias_version: str | None = None
    alias_deleted: bool = False
    reload_status: str = "SKIPPED"
    health_verified: bool | None = None
    serving_active_version: str | None = None
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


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
    reload_status: str = "SKIPPED"
    serving_active_version: str | None = None
    compensated: bool = False
    compensation_verified: bool | None = None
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


def count_consecutive_compensations(
    model_name: str,
    audit_file: Path | None = None,
) -> int:
    """Đếm số lần PROMOTION_COMPENSATION liên tiếp gần nhất (reset khi có MODEL_PROMOTION)."""
    target_file = audit_file or get_default_promotion_audit_file()
    if not target_file.exists():
        return 0

    try:
        lines = target_file.read_text(encoding="utf-8").splitlines()
    except Exception:
        return 0

    streak = 0
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("dry_run"):
            continue
        if record.get("model_name") != model_name:
            continue

        event = record.get("event")
        if event == EVENT_PROMOTION_COMPENSATION:
            streak += 1
        elif event == EVENT_MODEL_PROMOTION:
            break
    return streak


def check_promotion_circuit_breaker(
    model_name: str,
    max_consecutive_compensations: int = DEFAULT_CIRCUIT_BREAKER_LIMIT,
    audit_file: Path | None = None,
) -> tuple[bool, int, str]:
    """Kiểm tra Circuit Breaker chống lặp vô hạn khi Promotion Compensation xảy ra liên tiếp."""
    if max_consecutive_compensations <= 0:
        return True, 0, "Promotion Circuit Breaker đã tắt."

    streak = count_consecutive_compensations(model_name=model_name, audit_file=audit_file)
    if streak >= max_consecutive_compensations:
        msg = (
            f"CIRCUIT BREAKER OPEN (P1 ALERT): Đã xảy ra {streak} lần Promotion Compensation "
            f"liên tiếp cho '{model_name}' (ngưỡng: {max_consecutive_compensations}). "
            "Tạm dừng auto-promotion để MLOps kiểm tra Serving/hạ tầng "
            "(dùng --force sau khi đã khắc phục sự cố)."
        )
        return False, streak, msg
    return (
        True,
        streak,
        f"Circuit Breaker CLOSED ({streak}/{max_consecutive_compensations} compensation liên tiếp).",
    )


def trigger_serving_reload(
    serving_url: str,
    admin_token: str | None = None,
    timeout: int = DEFAULT_SERVING_TIMEOUT,
) -> tuple[bool, str | None, str]:
    """Gửi POST /reload tới Serving API và đọc model_version thực tế sau khi nạp."""
    reload_url = f"{serving_url.rstrip('/')}/reload"
    print(f"[*] Đang gửi tín hiệu Hot-Reload đến: {reload_url}...")
    headers = {"Content-Type": "application/json"}
    if admin_token:
        headers["X-Admin-Token"] = admin_token

    try:
        req = urllib.request.Request(
            reload_url,
            data=b"",
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                print(f"[!] Serving API trả về mã HTTP {resp.status} khi reload.")
                return False, None, f"HTTP_{resp.status}"
            data = json.loads(resp.read().decode("utf-8"))
            status = data.get("status")
            raw_ver = data.get("model_version")
            reloaded_ver = str(raw_ver) if raw_ver is not None and str(raw_ver).strip() else None
            if status != "reloaded":
                print(f"[!] Serving API trả về trạng thái reload bất thường: {status}")
                return False, reloaded_ver, f"UNEXPECTED_STATUS:{status}"
            print(
                f"[*] Serving API phản hồi POST /reload (HTTP 200) | Active Version: {reloaded_ver}"
            )
            return True, reloaded_ver, "SUCCESS"
    except urllib.error.HTTPError as ex:
        print(f"[!] Lỗi HTTP khi gọi POST {reload_url}: HTTP {ex.code} ({ex.reason})")
        return False, None, f"HTTP_{ex.code}"
    except Exception as ex:
        print(f"[!] Lỗi kết nối/timeout khi gọi POST {reload_url}: {ex}")
        return False, None, f"FAILED:{ex}"


def verify_serving_health(
    serving_url: str,
    expected_version: str,
    timeout: int = DEFAULT_SERVING_TIMEOUT,
) -> tuple[bool, str | None, str]:
    """Kiểm tra GET /health để xác nhận Serving đã nạp và chạy đúng model_version."""
    health_url = f"{serving_url.rstrip('/')}/health"
    try:
        req = urllib.request.Request(health_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, None, f"HEALTH_HTTP_{resp.status}"
            data = json.loads(resp.read().decode("utf-8"))
            model_loaded = data.get("model_loaded") is True
            raw_ver = data.get("model_version")
            active_ver = str(raw_ver) if raw_ver is not None and str(raw_ver).strip() else None
            if not model_loaded:
                return False, active_ver, "MODEL_NOT_LOADED"
            if active_ver != str(expected_version):
                return (
                    False,
                    active_ver,
                    f"HEALTH_VERSION_MISMATCH:expected={expected_version},actual={active_ver}",
                )
            return True, active_ver, "VERIFIED"
    except urllib.error.HTTPError as ex:
        return False, None, f"HEALTH_HTTP_{ex.code}"
    except Exception as ex:
        return False, None, f"HEALTH_FAILED:{ex}"


def get_existing_alias_version(
    client: MlflowClient,
    model_name: str,
    alias: str,
) -> str | None:
    """Đọc version hiện tại của một alias trên MLflow Registry (trả None nếu chưa tồn tại)."""
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias=alias)
        version = getattr(mv, "version", None)
        return str(version) if version is not None and str(version) != "None" else None
    except Exception:
        return None


def _attach_promotion_tags(
    client: MlflowClient,
    model_name: str,
    candidate_version: str,
    promoted_at: str,
    previous_champion_version: str | None = None,
) -> None:
    """Gắn metadata tags lên phiên bản đã thăng hạng thành công."""
    tags_to_set = {
        TAG_PROMOTED_AT: promoted_at,
        TAG_VERIFICATION_STATUS: "passed",
    }
    if previous_champion_version:
        tags_to_set[TAG_PROMOTED_FROM] = previous_champion_version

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


def _reload_and_verify_serving(
    expected_version: str,
    serving_url: str,
    admin_token: str | None,
    serving_timeout: int,
    reload_fn: Callable[[str, str | None, int], tuple[bool, str | None, str]],
    health_fn: Callable[[str, str, int], tuple[bool, str | None, str]],
) -> tuple[bool, str, str | None, str | None]:
    """Gọi POST /reload và xác minh GET /health khớp expected_version.

    Returns:
        (verified_ok, reload_status, active_version, failure_reason)
    """
    reload_ok, reloaded_ver, reload_detail = reload_fn(serving_url, admin_token, serving_timeout)
    if not reload_ok:
        return False, reload_detail, None, f"Serving POST /reload thất bại ({reload_detail})."
    if reloaded_ver != expected_version:
        return (
            False,
            "VERSION_MISMATCH",
            reloaded_ver,
            f"Serving nạp sai version sau POST /reload: "
            f"mong đợi '{expected_version}', thực tế '{reloaded_ver}'.",
        )
    health_ok, health_ver, health_detail = health_fn(serving_url, expected_version, serving_timeout)
    if not health_ok:
        return (
            False,
            "HEALTH_MISMATCH",
            health_ver,
            f"Serving GET /health không xác nhận được Version {expected_version} ({health_detail}).",
        )
    return True, "SUCCESS", health_ver or reloaded_ver, None


def compensate_failed_promotion(
    client: MlflowClient,
    model_name: str,
    candidate_version: str,
    reason: str,
    champion_alias: str = "champion",
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS,
    previous_champion_version: str | None = None,
    prior_previous_alias_version: str | None = None,
    previous_alias_was_modified: bool = False,
    serving_url: str = DEFAULT_SERVING_URL,
    admin_token: str | None = None,
    serving_timeout: int = DEFAULT_SERVING_TIMEOUT,
    audit_file: Path | None = None,
    reload_fn: Callable[[str, str | None, int], tuple[bool, str | None, str]] | None = None,
    health_fn: Callable[[str, str, int], tuple[bool, str | None, str]] | None = None,
    candidate_run_id: str | None = None,
) -> CompensationResult:
    """Thực thi Promotion Compensation (§6.3.1): khôi phục alias cũ (hoặc xóa @champion),
    reload + verify /health, KHÔNG gắn rollback_rejected=true, miễn rollback cooldown 30 phút.
    """
    active_reload_fn = reload_fn or trigger_serving_reload
    active_health_fn = health_fn or verify_serving_health
    had_previous = (
        previous_champion_version is not None and str(previous_champion_version) != "None"
    )
    comp_ts = datetime.now(timezone.utc).isoformat()

    print("\n" + "!" * 85)
    print(f"{'KÍCH HOẠT PROMOTION COMPENSATION (§6.3.1 CONTRACTS.md)':^85}")
    print("!" * 85)
    print(f"[!] Nguyên nhân          : {reason}")
    print(f"[!] Candidate bị hoàn tác: Version {candidate_version} (KHÔNG gắn rollback_rejected)")

    compensated = False
    restored_champ_ver: str | None = None
    restored_prev_ver: str | None = None
    alias_deleted = False
    comp_reload_status = "SKIPPED"
    comp_health_verified: bool | None = False
    comp_active_ver: str | None = None
    result_reason = reason
    details: dict[str, Any] = {}

    if had_previous:
        prev_champ_str = str(previous_champion_version)
        try:
            client.set_registered_model_alias(
                name=model_name, alias=champion_alias, version=prev_champ_str
            )
            restored_champ_ver = prev_champ_str
            compensated = True
            print(f"[*] Đã khôi phục '@{champion_alias}' -> Version {prev_champ_str} trên MLflow.")
        except Exception as ex:
            result_reason = f"P1 ALERT: Không thể khôi phục '@{champion_alias}': {ex}"
            print(f"[✗] {result_reason}")
            details["mlflow_restore_error"] = str(ex)

        if compensated and previous_alias_was_modified:
            try:
                if prior_previous_alias_version is not None and str(
                    prior_previous_alias_version
                ) not in ("None", prev_champ_str):
                    restored_prev_ver = str(prior_previous_alias_version)
                    client.set_registered_model_alias(
                        name=model_name, alias=previous_alias, version=restored_prev_ver
                    )
                    print(f"[*] Đã khôi phục '@{previous_alias}' -> Version {restored_prev_ver}.")
                else:
                    client.delete_registered_model_alias(name=model_name, alias=previous_alias)
                    print(f"[*] Đã gỡ '@{previous_alias}' về trạng thái ban đầu.")
            except Exception as ex:
                print(f"[!] Cảnh báo: Không thể khôi phục '@{previous_alias}' ({ex}).")
                details["previous_alias_restore_warning"] = str(ex)

        if compensated:
            r_ok, r_ver, r_detail = active_reload_fn(serving_url, admin_token, serving_timeout)
            h_ok, h_ver, h_detail = active_health_fn(serving_url, prev_champ_str, serving_timeout)
            comp_active_ver = h_ver if h_ver is not None else r_ver
            details.update(
                {"compensation_reload_detail": r_detail, "compensation_health_detail": h_detail}
            )
            r_matches = r_ok and r_ver == prev_champ_str
            comp_reload_status = (
                f"VERSION_MISMATCH:{r_ver}"
                if (r_ok and r_ver != prev_champ_str)
                else ("SUCCESS" if r_ok else r_detail)
            )
            comp_health_verified = r_matches and h_ok
            if comp_health_verified:
                print(
                    f"[✓] XÁC MINH BÙ TRỪ THÀNH CÔNG: Serving đang chạy đúng Version {prev_champ_str}."
                )
            else:
                print(
                    f"[!!!] P1 ALERT: MLflow đã về Version {prev_champ_str}, NHƯNG Serving không "
                    f"xác minh được (reload={comp_reload_status}, health={h_detail})."
                )
    else:
        try:
            client.delete_registered_model_alias(name=model_name, alias=champion_alias)
            compensated = True
            alias_deleted = True
            comp_reload_status = "NOT_REQUIRED"
            comp_health_verified = None
            print(f"[*] Lần deploy đầu -> Đã xóa alias '@{champion_alias}' khỏi MLflow.")
        except Exception as ex:
            result_reason = f"P1 ALERT: Không thể xóa alias '@{champion_alias}': {ex}"
            print(f"[✗] {result_reason}")
            details["mlflow_delete_alias_error"] = str(ex)

    record_promotion_audit(
        {
            "timestamp": comp_ts,
            "event": EVENT_PROMOTION_COMPENSATION,
            "dry_run": False,
            "model_name": model_name,
            "champion_alias": champion_alias,
            "previous_alias": previous_alias,
            "candidate_version": candidate_version,
            "candidate_run_id": candidate_run_id,
            "had_previous_champion": had_previous,
            "compensated": compensated,
            "restored_champion_version": restored_champ_ver,
            "restored_previous_alias_version": restored_prev_ver,
            "alias_deleted": alias_deleted,
            "reason": reason,
            "rejected_tagged": False,
            "compensation_reload_status": comp_reload_status,
            "compensation_health_verified": comp_health_verified,
            "serving_active_version": comp_active_ver,
        },
        audit_file=audit_file,
    )
    print("!" * 85 + "\n")

    return CompensationResult(
        compensated=compensated,
        had_previous_champion=had_previous,
        candidate_version=candidate_version,
        restored_champion_version=restored_champ_ver,
        restored_previous_alias_version=restored_prev_ver,
        alias_deleted=alias_deleted,
        reload_status=comp_reload_status,
        health_verified=comp_health_verified,
        serving_active_version=comp_active_ver,
        reason=result_reason,
        details=details,
    )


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
    attach_metadata: bool = True,
    record_audit: bool = True,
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
        f"[★] ĐÃ GÁN ALIAS THĂNG HẠNG: Model '{model_name}' Version {candidate_version} "
        f"-> '@{champion_alias}' trong MLflow Model Registry."
    )

    promoted_at = datetime.now(timezone.utc).isoformat()
    if attach_metadata:
        # Bước 3: Gắn metadata tags phục vụ Bake Window và truy vết
        _attach_promotion_tags(
            client=client,
            model_name=model_name,
            candidate_version=candidate_version,
            promoted_at=promoted_at,
            previous_champion_version=prev_saved,
        )

    if record_audit:
        # Bước 4: Ghi Audit Trail
        record_promotion_audit(
            {
                "timestamp": promoted_at,
                "event": EVENT_MODEL_PROMOTION,
                "dry_run": False,
                "model_name": model_name,
                "champion_alias": champion_alias,
                "previous_alias": previous_alias,
                "promoted_version": candidate_version,
                "previous_champion_version": prev_saved,
                "candidate_run_id": candidate_run_id,
                "reload_triggered": False,
                "reload_status": "SKIPPED",
            },
            audit_file=audit_file,
        )
        print(
            "[*] Gợi ý: Hãy gửi 'POST /reload' (hoặc chạy kèm --trigger-reload) "
            "để kích hoạt model mới và bật Promotion Compensation."
        )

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
    trigger_reload: bool = False,
    serving_url: str = DEFAULT_SERVING_URL,
    serving_timeout: int = DEFAULT_SERVING_TIMEOUT,
    admin_token: str | None = None,
    max_consecutive_compensations: int = DEFAULT_CIRCUIT_BREAKER_LIMIT,
    force: bool = False,
    reload_fn: Callable[[str, str | None, int], tuple[bool, str | None, str]] | None = None,
    health_fn: Callable[[str, str, int], tuple[bool, str | None, str]] | None = None,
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

    # 2. Lấy thông tin Champion hiện tại
    champion_metrics: dict[str, Any] | None = None
    champion_ver_str: str | None = None
    champion_created_str = "N/A"

    try:
        champ_ver = client.get_model_version_by_alias(name=model_name, alias=champion_alias)
        champion_ver_str = str(champ_ver.version)
        champion_created_str = format_timestamp(champ_ver.creation_timestamp)
        if champ_ver.run_id:
            champion_metrics = extract_metrics(
                client, champ_ver.run_id, f"Champion @{champion_alias}"
            )
            print(
                f"[*] Đã tải Champion hiện tại: Version {champion_ver_str} "
                f"(Tạo lúc: {champion_created_str}, Run ID: {champ_ver.run_id})"
            )
        else:
            print(
                f"[!] Cảnh báo: Model @{champion_alias} Version {champion_ver_str} "
                "không có run_id liên kết. Hệ thống sẽ chỉ kiểm chứng Lớp 1 (Baseline Gate)."
            )
    except ValueError as val_ex:
        print(f"[!] FAIL: {val_ex}")
        return VerificationResult(
            passed=False,
            gate_failed="champion_metrics_missing",
            champion_version=champion_ver_str,
            reason=str(val_ex),
        )
    except Exception as ex:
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

    # Guardrail: Chỉ chấp nhận Model Version ở trạng thái READY (đồng bộ rollback_champion.py)
    cand_status = getattr(cand_model_obj, "status", None) if cand_model_obj is not None else None
    if cand_status not in ("READY", None):
        msg = (
            f"Candidate Version {resolved_ver_str} đang ở trạng thái '{cand_status}', "
            "chưa sẵn sàng để phục vụ (chỉ chấp nhận 'READY')."
        )
        print(f"[✗] CHẶN BỞI GUARDRAIL: {msg}")
        return VerificationResult(
            passed=False,
            gate_failed="candidate_not_ready",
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

    # 4. Đánh giá tuần tự từng lớp
    eval_res = evaluate_gates(cand_metrics, champion_metrics)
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

    mae_op = "<" if eval_res["g1_mae_pass"] else ">="
    cand_mae_str = f"{cand_metrics['mae']:.2f} {mae_op} {cand_metrics['persistence_mae']:.2f}"
    g1_mae_res = "ĐẠT (PASS)" if eval_res["g1_mae_pass"] else "KHÔNG ĐẠT"
    print(
        f"{'1.1. Lớp 1: MAE < Persistence':<35} | {'Thấp hơn baseline':<20} | "
        f"{cand_mae_str:<12} | {g1_mae_res}"
    )

    rmse_op = "<" if eval_res["g1_rmse_pass"] else ">="
    cand_rmse_str = f"{cand_metrics['rmse']:.2f} {rmse_op} {cand_metrics['persistence_rmse']:.2f}"
    g1_rmse_res = "ĐẠT (PASS)" if eval_res["g1_rmse_pass"] else "KHÔNG ĐẠT"
    print(
        f"{'1.2. Lớp 1: RMSE < Persistence':<35} | {'Thấp hơn baseline':<20} | "
        f"{cand_rmse_str:<12} | {g1_rmse_res}"
    )

    if not eval_res["g1_pass"]:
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
            details=eval_res,
        )

    print(
        f"{'--> Đánh giá Lớp 1 (Baseline Gate)':<35} | {'Đạt cả MAE & RMSE':<20} | "
        f"{'ĐÃ ĐẠT':<12} | CHUYỂN TIẾP XÉT LỚP 2"
    )
    print("-" * 85)
    print("[*] ĐANG XÉT LỚP 2: So sánh Candidate với Champion hiện tại...")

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
    reload_status = "SKIPPED"
    serving_active_ver: str | None = None
    if promote:
        if resolved_ver_str and resolved_ver_str != "Candidate":
            if trigger_reload and not force:
                cb_ok, cb_streak, cb_msg = check_promotion_circuit_breaker(
                    model_name=model_name,
                    max_consecutive_compensations=max_consecutive_compensations,
                    audit_file=audit_file,
                )
                if not cb_ok:
                    print(f"[✗] {cb_msg}")
                    return VerificationResult(
                        passed=False,
                        dry_run=dry_run,
                        gate_failed="circuit_breaker_open",
                        candidate_version=resolved_ver_str,
                        candidate_run_id=resolved_run_id,
                        champion_version=champion_ver_str,
                        reload_status="BLOCKED_CIRCUIT_BREAKER",
                        reason=cb_msg,
                        details={**eval_res, "consecutive_compensations": cb_streak},
                    )

            prior_previous_ver: str | None = None
            if (
                trigger_reload
                and not dry_run
                and champion_ver_str not in (None, "None", resolved_ver_str)
            ):
                prior_previous_ver = get_existing_alias_version(client, model_name, previous_alias)
                if prior_previous_ver == champion_ver_str:
                    prior_previous_ver = None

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
                    attach_metadata=not trigger_reload,
                    record_audit=not trigger_reload,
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

            if trigger_reload and dry_run:
                reload_status = "DRY_RUN"
                print(
                    f"[DRY-RUN] Sẽ gửi POST {serving_url.rstrip('/')}/reload và xác minh "
                    f"GET /health == Version {resolved_ver_str}."
                )
            elif trigger_reload:
                active_reload_fn = reload_fn or trigger_serving_reload
                active_health_fn = health_fn or verify_serving_health
                verified_ok, reload_status, serving_active_ver, failure_reason = (
                    _reload_and_verify_serving(
                        expected_version=resolved_ver_str,
                        serving_url=serving_url,
                        admin_token=admin_token,
                        serving_timeout=serving_timeout,
                        reload_fn=active_reload_fn,
                        health_fn=active_health_fn,
                    )
                )
                if verified_ok:
                    promoted_at = datetime.now(timezone.utc).isoformat()
                    _attach_promotion_tags(
                        client, model_name, resolved_ver_str, promoted_at, prev_saved
                    )
                    record_promotion_audit(
                        {
                            "timestamp": promoted_at,
                            "event": EVENT_MODEL_PROMOTION,
                            "dry_run": False,
                            "model_name": model_name,
                            "champion_alias": champion_alias,
                            "previous_alias": previous_alias,
                            "promoted_version": resolved_ver_str,
                            "previous_champion_version": prev_saved,
                            "candidate_run_id": resolved_run_id,
                            "reload_triggered": True,
                            "reload_status": "SUCCESS",
                            "serving_active_version": serving_active_ver,
                        },
                        audit_file=audit_file,
                    )
                    print(f"[✓] XÁC MINH SERVING THÀNH CÔNG: Version {resolved_ver_str}.\n")
                else:
                    comp_res = compensate_failed_promotion(
                        client=client,
                        model_name=model_name,
                        candidate_version=resolved_ver_str,
                        reason=failure_reason or "Serving reload verification failed.",
                        champion_alias=champion_alias,
                        previous_alias=previous_alias,
                        previous_champion_version=champion_ver_str,
                        prior_previous_alias_version=prior_previous_ver,
                        previous_alias_was_modified=prev_saved is not None,
                        serving_url=serving_url,
                        admin_token=admin_token,
                        serving_timeout=serving_timeout,
                        audit_file=audit_file,
                        reload_fn=active_reload_fn,
                        health_fn=active_health_fn,
                        candidate_run_id=resolved_run_id,
                    )
                    comp_verified = comp_res.compensated and (
                        comp_res.health_verified is True or comp_res.alias_deleted
                    )
                    if max_consecutive_compensations > 0:
                        streak = count_consecutive_compensations(model_name, audit_file)
                        if streak >= max_consecutive_compensations:
                            print(
                                f"[!!!] P1 ALERT: Circuit Breaker OPEN sau {streak} lần "
                                f"Promotion Compensation liên tiếp cho '{model_name}'."
                            )
                    return VerificationResult(
                        passed=False,
                        promoted=False,
                        gate_failed="promotion_compensation",
                        candidate_version=resolved_ver_str,
                        candidate_run_id=resolved_run_id,
                        champion_version=champion_ver_str,
                        reload_status=reload_status,
                        serving_active_version=comp_res.serving_active_version,
                        compensated=comp_res.compensated,
                        compensation_verified=comp_verified,
                        reason=f"Promotion thất bại và đã chạy Compensation: {failure_reason}",
                        details={
                            **eval_res,
                            "compensation": {
                                "had_previous_champion": comp_res.had_previous_champion,
                                "restored_champion_version": comp_res.restored_champion_version,
                                "restored_previous_alias_version": (
                                    comp_res.restored_previous_alias_version
                                ),
                                "alias_deleted": comp_res.alias_deleted,
                                "reload_status": comp_res.reload_status,
                                "health_verified": comp_res.health_verified,
                            },
                        },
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
        reload_status=reload_status,
        serving_active_version=serving_active_ver,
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
        "--trigger-reload",
        action="store_true",
        default=os.getenv("TRIGGER_RELOAD", "false").lower() in ("true", "1", "yes"),
        help=(
            "Gửi POST /reload và xác minh GET /health sau khi promote; tự động chạy "
            "Promotion Compensation (§6.3.1) nếu reload lỗi hoặc load sai version"
        ),
    )
    parser.add_argument(
        "--serving-url",
        type=str,
        default=os.getenv("SERVING_URL", DEFAULT_SERVING_URL),
        help=f"URL của Serving API để reload và kiểm tra /health (mặc định: '{DEFAULT_SERVING_URL}')",
    )
    parser.add_argument(
        "--serving-timeout",
        type=int,
        default=int(os.getenv("SERVING_TIMEOUT", str(DEFAULT_SERVING_TIMEOUT))),
        help=f"Timeout (giây) khi gọi Serving API (mặc định: {DEFAULT_SERVING_TIMEOUT})",
    )
    parser.add_argument(
        "--max-consecutive-compensations",
        type=int,
        default=int(
            os.getenv("PROMOTION_CIRCUIT_BREAKER_LIMIT", str(DEFAULT_CIRCUIT_BREAKER_LIMIT))
        ),
        help=(
            "Ngưỡng Circuit Breaker chặn auto-promotion sau N lần Promotion Compensation "
            f"liên tiếp (mặc định: {DEFAULT_CIRCUIT_BREAKER_LIMIT}; đặt 0 để tắt)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Bỏ qua Promotion Circuit Breaker khi chạy kèm --trigger-reload "
            "(chỉ dùng sau khi đã khắc phục sự cố Serving/hạ tầng)"
        ),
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
        trigger_reload=args.trigger_reload,
        serving_url=args.serving_url,
        serving_timeout=args.serving_timeout,
        admin_token=os.getenv("ADMIN_API_TOKEN"),
        max_consecutive_compensations=args.max_consecutive_compensations,
        force=args.force,
    )
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
