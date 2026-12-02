import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import mlflow
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

DEFAULT_PREVIOUS_ALIAS = "previous_champion"
DEFAULT_COOLDOWN_MINUTES = 30
TAG_ROLLBACK_REJECTED = "rollback_rejected"
TAG_ROLLBACK_REASON = "rollback_reason"
TAG_ROLLBACK_AT = "rollback_at"


@dataclass
class RollbackResult:
    """Kết quả thực thi quy trình rollback model champion."""

    success: bool
    skipped: bool = False
    dry_run: bool = False
    mode: str = "manual"
    from_version: str | None = None
    to_version: str | None = None
    reload_status: str = "SKIPPED"
    rejected_tagged: bool = False
    reason: str = ""
    message: str = ""


def _display_path(path: Path) -> str:
    """Hiển thị đường dẫn tương đối nếu cùng ổ đĩa/thư mục, tránh lỗi trên Windows."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def format_timestamp(ts_ms: int | float | None) -> str:
    """Chuyển đổi epoch milliseconds sang chuỗi thời gian UTC dễ đọc."""
    if not ts_ms:
        return "N/A"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_version_metrics(client: MlflowClient, run_id: str | None) -> dict[str, Any]:
    """Trích xuất metrics chính của run nếu có."""
    if not run_id:
        return {}
    try:
        run = client.get_run(run_id)
        m = run.data.metrics
        return {
            "mae": f"{m['mae']:.2f}" if "mae" in m else "N/A",
            "rmse": f"{m['rmse']:.2f}" if "rmse" in m else "N/A",
        }
    except Exception:
        return {}


def get_default_audit_file() -> Path:
    """Đường dẫn mặc định của file Audit Log cho sự kiện rollback."""
    return Path(__file__).resolve().parent.parent / "logs" / "rollback_audit.jsonl"


def record_audit_log(
    log_data: dict[str, Any],
    audit_file: Path | None = None,
) -> bool:
    """Ghi nhật ký kiểm toán (Audit Trail) phục vụ truy vết MLOps Governance."""
    target_file = audit_file or get_default_audit_file()
    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with open(target_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_data, ensure_ascii=False) + "\n")
        print(f"[*] Đã ghi nhận Audit Log tại: {_display_path(target_file)}")
        return True
    except Exception as ex:
        print(f"[!] Cảnh báo: Không thể ghi audit log: {ex}")
        return False


def read_last_rollback_timestamp(
    audit_file: Path | None = None,
    model_name: str | None = None,
) -> datetime | None:
    """Đọc mốc thời gian rollback thực tế gần nhất từ file audit JSONL."""
    target_file = audit_file or get_default_audit_file()
    if not target_file.exists():
        return None

    try:
        lines = target_file.read_text(encoding="utf-8").splitlines()
    except Exception:
        return None

    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("event") != "MODEL_ROLLBACK":
            continue
        if record.get("dry_run"):
            continue
        if model_name and record.get("model_name") != model_name:
            continue
        ts_str = record.get("timestamp")
        if not ts_str:
            continue
        try:
            parsed = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            continue
    return None


def check_rollback_cooldown(
    model_name: str,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    audit_file: Path | None = None,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """Kiểm tra lớp bảo vệ cooldown (anti-flapping) giữa 2 lần auto-rollback liên tiếp."""
    if cooldown_minutes <= 0:
        return True, "Cooldown disabled."

    last_ts = read_last_rollback_timestamp(audit_file=audit_file, model_name=model_name)
    if last_ts is None:
        return True, "Chưa có lịch sử rollback trước đó."

    current_time = now or datetime.now(timezone.utc)
    elapsed = current_time - last_ts
    min_delta = timedelta(minutes=cooldown_minutes)
    if elapsed < min_delta:
        remaining_sec = int((min_delta - elapsed).total_seconds())
        remaining_min = max(1, (remaining_sec + 59) // 60)
        return (
            False,
            f"Đang trong thời gian cooldown chống lặp (Anti-Flapping): lần rollback gần nhất "
            f"cách đây {int(elapsed.total_seconds() // 60)} phút. Cần chờ thêm ~{remaining_min} "
            f"phút (hoặc dùng --force để ghi đè khẩn cấp).",
        )
    return True, "Đã qua thời gian cooldown."


def is_version_rejected(model_version: Any) -> bool:
    """Kiểm tra xem phiên bản đích có đang bị gắn cờ rollback_rejected=true hay không."""
    tags = getattr(model_version, "tags", None) or {}
    return str(tags.get(TAG_ROLLBACK_REJECTED, "")).lower() == "true"


def resolve_target_version(
    client: MlflowClient,
    model_name: str,
    to_version: str | None = None,
    auto: bool = False,
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS,
) -> str:
    """Xác định version mục tiêu từ --to-version hoặc tự động từ alias @previous_champion."""
    if to_version is not None and str(to_version).strip():
        return str(to_version).strip()

    if auto:
        try:
            prev_model = client.get_model_version_by_alias(
                name=model_name,
                alias=previous_alias,
            )
            return str(prev_model.version)
        except Exception as ex:
            raise ValueError(
                f"Không thể tự động rollback: chưa tìm thấy alias '@{previous_alias}' cho "
                f"model '{model_name}' trong MLflow Registry ({ex}). "
                "Hệ thống không tự trừ lùi (version - 1) để tránh quay về bản từng bị từ chối. "
                "Hãy chỉ định rõ --to-version <ver> hoặc đảm bảo verify_champion.py đã lưu "
                f"@{previous_alias}."
            ) from ex

    raise ValueError("Phải chỉ định --to-version <ver> (thủ công) hoặc --auto (tự động).")


def trigger_serving_reload(
    serving_url: str,
    admin_token: str | None = None,
    timeout: int = 10,
) -> str:
    """Gửi yêu cầu POST /reload tới Serving API để nạp lại model mới tức thì."""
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
            if resp.status == 200:
                data = json.loads(resp.read().decode())
                reloaded_ver = data.get("model_version", "unknown")
                print(f"[✓] Serving API đã Hot-Reload thành công! Active Version: {reloaded_ver}")
                return "SUCCESS"
            print(f"[!] Cảnh báo: Serving API trả về mã HTTP {resp.status}")
            return f"HTTP_{resp.status}"
    except Exception as ex:
        print(
            f"[!] CẢNH BÁO: Đã đổi alias trên MLflow nhưng không thể reload Serving API ({ex}).\n"
            f"    -> Hãy đảm bảo Service đang chạy và reload thủ công: POST {reload_url}"
        )
        return "FAILED"


def tag_faulty_version(
    client: MlflowClient,
    model_name: str,
    version: str,
    reason: str,
    timestamp_iso: str,
) -> bool:
    """Đánh dấu phiên bản vừa bị hạ bệ để pipeline retraining không promote lại bản lỗi."""
    tags = {
        TAG_ROLLBACK_REJECTED: "true",
        TAG_ROLLBACK_REASON: reason[:250],
        TAG_ROLLBACK_AT: timestamp_iso,
    }
    try:
        for key, value in tags.items():
            client.set_model_version_tag(
                name=model_name,
                version=version,
                key=key,
                value=value,
            )
        print(
            f"[*] Đã gắn tag '{TAG_ROLLBACK_REJECTED}=true' lên Version {version} "
            "để ngăn tái thăng hạng bản lỗi."
        )
        return True
    except Exception as ex:
        print(f"[!] Cảnh báo: Không thể gắn tag lỗi lên Version {version}: {ex}")
        return False


def execute_rollback(
    client: MlflowClient,
    model_name: str,
    alias: str = "champion",
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS,
    to_version: str | None = None,
    auto: bool = False,
    trigger_reload: bool = False,
    serving_url: str = "http://localhost:8000",
    reason: str | None = None,
    skip_confirm: bool = False,
    dry_run: bool = False,
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES,
    force: bool = False,
    mark_rejected: bool = False,
    audit_file: Path | None = None,
    confirm_fn: Callable[[str], str] = input,
    admin_token: str | None = None,
    now: datetime | None = None,
) -> RollbackResult:
    """Thực thi quy trình rollback (hỗ trợ cả chế độ tự động --auto và thủ công)."""
    mode = "auto" if auto else "manual"
    effective_skip_confirm = auto or skip_confirm
    should_mark_rejected = auto or mark_rejected
    effective_reason = reason or (
        "Automated rollback triggered by SLA/quality guardrail"
        if auto
        else "Manual rollback triggered by operator"
    )

    print("=" * 85)
    print(f"{'QUY TRÌNH ROLLBACK CHO MODEL CHAMPION':^85}")
    print("=" * 85)
    print(f"[*] Chế độ               : {mode.upper()}{' (DRY-RUN)' if dry_run else ''}")
    print(f"[*] Registered Model     : {model_name}")
    print(f"[*] Target Alias         : @{alias}")
    print(f"[*] Lý do                : {effective_reason}")
    print("-" * 85)

    # BƯỚC 1: Lấy thông tin Champion hiện tại
    current_champ_ver: str | None = None
    current_champ_run: str | None = None
    try:
        champ_ver = client.get_model_version_by_alias(name=model_name, alias=alias)
        current_champ_ver = str(champ_ver.version)
        current_champ_run = champ_ver.run_id
    except Exception as ex:
        print(f"[!] Cảnh báo: Hiện tại chưa có model nào gắn alias @{alias} ({ex})")

    # BƯỚC 2: Xác định Version mục tiêu (từ --to-version hoặc @previous_champion)
    try:
        resolved_target_ver = resolve_target_version(
            client=client,
            model_name=model_name,
            to_version=to_version,
            auto=auto,
            previous_alias=previous_alias,
        )
    except ValueError as ex:
        print(f"[✗] LỖI: {ex}")
        return RollbackResult(
            success=False,
            dry_run=dry_run,
            mode=mode,
            from_version=current_champ_ver,
            reason=effective_reason,
            message=str(ex),
        )

    print(f"[*] Rollback về Version  : {resolved_target_ver}")

    if current_champ_ver == resolved_target_ver:
        msg = f"Model Version {resolved_target_ver} HIỆN ĐÃ LÀ @{alias}! Không cần rollback."
        print(f"[!] CẢNH BÁO: {msg}")
        return RollbackResult(
            success=True,
            skipped=True,
            dry_run=dry_run,
            mode=mode,
            from_version=current_champ_ver,
            to_version=resolved_target_ver,
            reason=effective_reason,
            message=msg,
        )

    # BƯỚC 3: Kiểm tra Version mục tiêu có tồn tại và sẵn sàng (READY) không
    try:
        target_model = client.get_model_version(name=model_name, version=resolved_target_ver)
    except Exception as ex:
        msg = (
            f"Không tìm thấy Version {resolved_target_ver} trong Registry của '{model_name}': {ex}"
        )
        print(f"[✗] LỖI: {msg}")
        return RollbackResult(
            success=False,
            dry_run=dry_run,
            mode=mode,
            from_version=current_champ_ver,
            to_version=resolved_target_ver,
            reason=effective_reason,
            message=msg,
        )

    target_status = getattr(target_model, "status", None)
    if target_status not in ("READY", None):
        msg = (
            f"Model Version {resolved_target_ver} đang ở trạng thái '{target_status}', "
            "không sẵn sàng để phục vụ (chỉ chấp nhận 'READY')."
        )
        print(f"[✗] LỖI: {msg}")
        return RollbackResult(
            success=False,
            dry_run=dry_run,
            mode=mode,
            from_version=current_champ_ver,
            to_version=resolved_target_ver,
            reason=effective_reason,
            message=msg,
        )

    # BƯỚC 4: Các lớp bảo vệ tự động (Anti-Flapping & Circuit Breaker)
    if auto and not force:
        if is_version_rejected(target_model):
            msg = (
                f"CIRCUIT BREAKER: Phiên bản đích Version {resolved_target_ver} cũng đang gắn "
                f"tag '{TAG_ROLLBACK_REJECTED}=true'. Dừng auto-rollback để tránh vòng lặp lỗi "
                "và báo động P1 cho MLOps (dùng --force để ghi đè khẩn cấp)."
            )
            print(f"[✗] {msg}")
            return RollbackResult(
                success=False,
                dry_run=dry_run,
                mode=mode,
                from_version=current_champ_ver,
                to_version=resolved_target_ver,
                reason=effective_reason,
                message=msg,
            )

        cooldown_ok, cooldown_msg = check_rollback_cooldown(
            model_name=model_name,
            cooldown_minutes=cooldown_minutes,
            audit_file=audit_file,
            now=now,
        )
        if not cooldown_ok:
            print(f"[✗] CHẶN BỞI COOLDOWN: {cooldown_msg}")
            return RollbackResult(
                success=False,
                dry_run=dry_run,
                mode=mode,
                from_version=current_champ_ver,
                to_version=resolved_target_ver,
                reason=effective_reason,
                message=cooldown_msg,
            )

    # Bảng so sánh trước khi thực thi
    cur_metrics = get_version_metrics(client, current_champ_run)
    tgt_metrics = get_version_metrics(client, target_model.run_id)
    cur_run_disp = (str(current_champ_run)[:16] + "...") if current_champ_run else "N/A"
    tgt_run_disp = (str(target_model.run_id)[:16] + "...") if target_model.run_id else "N/A"

    print(
        f"{'Trường thông tin':<25} | {'Champion hiện tại':<25} | "
        f"{'Version mục tiêu (Rollback về)':<25}"
    )
    print("-" * 85)
    print(f"{'Version':<25} | {str(current_champ_ver):<25} | {resolved_target_ver:<25}")
    print(f"{'Run ID':<25} | {cur_run_disp:<25} | {tgt_run_disp:<25}")
    print(
        f"{'MAE (µg/m³)':<25} | {cur_metrics.get('mae', 'N/A'):<25} | "
        f"{tgt_metrics.get('mae', 'N/A'):<25}"
    )
    print(
        f"{'RMSE (µg/m³)':<25} | {cur_metrics.get('rmse', 'N/A'):<25} | "
        f"{tgt_metrics.get('rmse', 'N/A'):<25}"
    )
    print("-" * 85)

    # BƯỚC 5: Chế độ chạy thử (Dry-Run)
    if dry_run:
        msg = (
            f"[DRY-RUN] Kiểm tra hợp lệ: sẽ chuyển @{alias} từ Version {current_champ_ver} "
            f"về Version {resolved_target_ver} (reload={trigger_reload}). Không thay đổi MLflow."
        )
        print(msg)
        return RollbackResult(
            success=True,
            dry_run=True,
            mode=mode,
            from_version=current_champ_ver,
            to_version=resolved_target_ver,
            reload_status="DRY_RUN",
            reason=effective_reason,
            message=msg,
        )

    # BƯỚC 6: Xác nhận thủ công (chỉ hỏi khi chạy tay và không có --skip-confirm)
    if not effective_skip_confirm:
        confirm = confirm_fn(
            f"[?] Bạn có chắc chắn muốn chuyển alias @{alias} về Version "
            f"{resolved_target_ver}? (y/N): "
        )
        if confirm.lower() not in ("y", "yes"):
            msg = "Hủy thao tác rollback theo lựa chọn của người dùng."
            print(f"[-] {msg}")
            return RollbackResult(
                success=True,
                skipped=True,
                dry_run=False,
                mode=mode,
                from_version=current_champ_ver,
                to_version=resolved_target_ver,
                reason=effective_reason,
                message=msg,
            )

    # BƯỚC 7: Dời alias @champion trên MLflow
    try:
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=resolved_target_ver,
        )
        print(
            f"\n[✓] THÀNH CÔNG: Đã chuyển alias @{alias} sang Version {resolved_target_ver} "
            "trên MLflow Registry!"
        )
    except Exception as ex:
        msg = f"Lỗi khi chuyển alias trên MLflow: {ex}"
        print(f"[✗] {msg}")
        return RollbackResult(
            success=False,
            dry_run=False,
            mode=mode,
            from_version=current_champ_ver,
            to_version=resolved_target_ver,
            reason=effective_reason,
            message=msg,
        )

    # BƯỚC 8: Đánh dấu phiên bản lỗi vừa bị hạ bệ (tự động khi --auto hoặc --mark-rejected)
    ts_iso = (now or datetime.now(timezone.utc)).isoformat()
    rejected_tagged = False
    if current_champ_ver is not None and should_mark_rejected:
        rejected_tagged = tag_faulty_version(
            client=client,
            model_name=model_name,
            version=current_champ_ver,
            reason=effective_reason,
            timestamp_iso=ts_iso,
        )

    # BƯỚC 9: Kích hoạt Hot-Reload trên Serving (nếu yêu cầu)
    reload_status = "SKIPPED"
    if trigger_reload:
        reload_status = trigger_serving_reload(
            serving_url=serving_url,
            admin_token=admin_token,
        )

    # BƯỚC 10: Ghi nhận Audit Trail
    audit_record = {
        "timestamp": ts_iso,
        "event": "MODEL_ROLLBACK",
        "mode": mode,
        "dry_run": False,
        "model_name": model_name,
        "alias": alias,
        "previous_alias": previous_alias,
        "from_version": current_champ_ver,
        "to_version": resolved_target_ver,
        "from_run_id": current_champ_run,
        "to_run_id": target_model.run_id,
        "reason": effective_reason,
        "rejected_tagged": rejected_tagged,
        "reload_triggered": trigger_reload,
        "reload_status": reload_status,
    }
    record_audit_log(audit_record, audit_file=audit_file)

    print("=" * 85)
    print(
        f"[✓] HOÀN TẤT ROLLBACK ({mode.upper()}): Model '{model_name}' @{alias} "
        f"hiện là Version {resolved_target_ver}.\n"
    )
    return RollbackResult(
        success=True,
        skipped=False,
        dry_run=False,
        mode=mode,
        from_version=current_champ_ver,
        to_version=resolved_target_ver,
        reload_status=reload_status,
        rejected_tagged=rejected_tagged,
        reason=effective_reason,
        message=f"Đã rollback '{model_name}' @{alias} về Version {resolved_target_ver}.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Khởi tạo CLI parser cho rollback_champion.py."""
    parser = argparse.ArgumentParser(
        description="Quy trình Rollback (thủ công & tự động) cho Model Champion trong MLflow."
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--to-version",
        type=str,
        help="Version cụ thể cần rollback về ở chế độ thủ công (ví dụ: '1')",
    )
    target_group.add_argument(
        "--auto",
        action="store_true",
        help=(
            "Chế độ tự động: tra alias @previous_champion, bỏ hỏi xác nhận (y/N), "
            "tự động POST /reload và áp dụng lớp bảo vệ cooldown/circuit breaker"
        ),
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=os.getenv("MODEL_NAME", "pm25_forecasting"),
        help="Tên mô hình trong MLflow Model Registry (mặc định: 'pm25_forecasting')",
    )
    parser.add_argument(
        "--alias",
        type=str,
        default=os.getenv("MODEL_ALIAS", "champion"),
        help="Alias cần di chuyển (mặc định: 'champion')",
    )
    parser.add_argument(
        "--previous-alias",
        type=str,
        default=os.getenv("PREVIOUS_MODEL_ALIAS", DEFAULT_PREVIOUS_ALIAS),
        help="Alias lưu Champion tiền nhiệm cho chế độ --auto (mặc định: 'previous_champion')",
    )
    parser.add_argument(
        "--serving-url",
        type=str,
        default=os.getenv("SERVING_URL", "http://localhost:8000"),
        help="URL của Serving API để gọi hot-reload (mặc định: 'http://localhost:8000')",
    )
    parser.add_argument(
        "--trigger-reload",
        action="store_true",
        help="Gửi request POST /reload đến Serving API sau khi rollback (mặc định bật khi --auto)",
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Tắt tự động gửi POST /reload khi chạy ở chế độ --auto",
    )
    parser.add_argument(
        "--reason",
        type=str,
        default=None,
        help="Lý do thực hiện rollback (lưu lại vào Audit Log và tag bản lỗi)",
    )
    parser.add_argument(
        "--skip-confirm",
        action="store_true",
        help="Bỏ qua bước hỏi xác nhận (y/N) khi chạy thủ công với --to-version",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử kiểm tra toàn bộ điều kiện & guardrails mà không sửa MLflow hay reload",
    )
    parser.add_argument(
        "--cooldown-minutes",
        type=int,
        default=int(os.getenv("ROLLBACK_COOLDOWN_MINUTES", str(DEFAULT_COOLDOWN_MINUTES))),
        help="Thời gian giãn cách tối thiểu (phút) giữa 2 lần auto-rollback (mặc định: 30)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bỏ qua cooldown và kiểm tra rollback_rejected (chỉ dùng cho xử lý sự cố khẩn cấp)",
    )
    parser.add_argument(
        "--mark-rejected",
        action="store_true",
        help=(
            "Gắn tag rollback_rejected=true lên phiên bản vừa bị hạ bệ ở chế độ thủ công "
            "(mặc định luôn bật khi --auto)"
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
    print(f"[*] MLflow Tracking URI : {tracking_uri}")

    should_reload = (not args.no_reload) if args.auto else args.trigger_reload
    client = MlflowClient(tracking_uri=tracking_uri)
    result = execute_rollback(
        client=client,
        model_name=args.model_name,
        alias=args.alias,
        previous_alias=args.previous_alias,
        to_version=args.to_version,
        auto=args.auto,
        trigger_reload=should_reload,
        serving_url=args.serving_url,
        reason=args.reason,
        skip_confirm=args.skip_confirm,
        dry_run=args.dry_run,
        cooldown_minutes=args.cooldown_minutes,
        force=args.force,
        mark_rejected=args.mark_rejected,
        admin_token=os.getenv("ADMIN_API_TOKEN"),
    )
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
