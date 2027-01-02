"""資料源健康度與缺漏警示追蹤器（core/health.py）。

用途：
  1. 在程式執行過程中，集中記錄任何資料源失敗、降級（fallback）、限流或子步驟異常。
  2. 產出結構化清單寫入 JSON 摘要（`data_health`），並渲染醒目 HTML 警示橫幅嵌入信件報表，
     讓使用者一眼看出哪些欄位或資料源缺漏，絕不靜默寄出殘缺報表。
  3. 支援 GitHub Actions workflow 子步驟（如 `etf_tracker.py`、`short_term_exit_monitor.py`）
     透過 `workflow_step_warnings.json` 回報異常，取代原本 `|| true` 的靜默吞錯。
"""
from __future__ import annotations

import html
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.config import now_tw
from core.logging_utils import get_logger

logger = get_logger("core.health")

WORKFLOW_WARNINGS_FILE = "workflow_step_warnings.json"


@dataclass(frozen=True)
class DataIssue:
    """單一資料源異常或降級紀錄。"""

    source: str
    severity: str  # "warning" | "error"
    message: str
    impact: str = ""
    timestamp_tw: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


class DataHealthTracker:
    """執行緒安全之資料源健康度追蹤器。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._issues: list[DataIssue] = []
        self._seen_keys: set[tuple[str, str, str]] = set()

    def clear(self) -> None:
        with self._lock:
            self._issues.clear()
            self._seen_keys.clear()

    def record(
        self,
        source: str,
        message: str,
        *,
        severity: str = "warning",
        impact: str = "",
    ) -> None:
        """記錄一筆資料源異常（自動去重並寫入日誌）。"""
        sev = "error" if severity == "error" else "warning"
        key = (source.strip(), sev, message.strip())
        ts = now_tw().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            if key in self._seen_keys:
                return
            self._seen_keys.add(key)
            self._issues.append(
                DataIssue(
                    source=source.strip(),
                    severity=sev,
                    message=message.strip(),
                    impact=impact.strip(),
                    timestamp_tw=ts,
                )
            )
        log_fn = logger.error if sev == "error" else logger.warning
        suffix = f"（影響：{impact}）" if impact else ""
        log_fn("[%s] %s%s", source, message, suffix)

    def issues(self) -> list[DataIssue]:
        with self._lock:
            return list(self._issues)

    def has_issues(self) -> bool:
        with self._lock:
            return bool(self._issues)

    def summary_dict(self) -> dict[str, Any]:
        items = self.issues()
        error_count = sum(1 for item in items if item.severity == "error")
        warning_count = sum(1 for item in items if item.severity != "error")
        status = "degraded" if items else "healthy"
        if error_count > 0:
            status = "error"
        return {
            "status": status,
            "error_count": error_count,
            "warning_count": warning_count,
            "total_issues": len(items),
            "issues": [item.to_dict() for item in items],
        }


_DEFAULT_TRACKER = DataHealthTracker()


def get_health_tracker() -> DataHealthTracker:
    """取得目前執行期共用的資料健康度追蹤器。"""
    return _DEFAULT_TRACKER


def reset_health_tracker() -> DataHealthTracker:
    """重置共用追蹤器（於主流程起點或單元測試呼叫）。"""
    _DEFAULT_TRACKER.clear()
    return _DEFAULT_TRACKER


def record_data_issue(
    source: str,
    message: str,
    *,
    severity: str = "warning",
    impact: str = "",
    tracker: DataHealthTracker | None = None,
) -> None:
    """便利函式：向指定或全域追蹤器記錄資料缺漏／降級事件。"""
    target = tracker or _DEFAULT_TRACKER
    target.record(source, message, severity=severity, impact=impact)


def load_workflow_step_warnings(
    base_dir: Path,
    *,
    filename: str = WORKFLOW_WARNINGS_FILE,
    tracker: DataHealthTracker | None = None,
) -> list[DataIssue]:
    """讀取 GitHub Actions 前置步驟寫入的異常記錄，並匯入追蹤器。"""
    warn_path = base_dir / filename
    if not warn_path.exists():
        return []
    target = tracker or _DEFAULT_TRACKER
    loaded: list[DataIssue] = []
    try:
        raw = json.loads(warn_path.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else raw.get("warnings", [])
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            src = str(entry.get("source") or entry.get("step") or "workflow").strip()
            msg = str(entry.get("message") or "前置排程步驟執行失敗").strip()
            sev = str(entry.get("severity") or "error").strip()
            imp = str(entry.get("impact") or "").strip()
            target.record(src, msg, severity=sev, impact=imp)
            loaded.append(DataIssue(source=src, severity=sev, message=msg, impact=imp))
    except (OSError, ValueError, TypeError) as exc:
        target.record(
            "workflow_warnings",
            f"無法解析前置排程警示檔 {filename}: {exc}",
            severity="warning",
            impact="部分前置步驟健康狀態無法確認",
        )
    return loaded


def append_workflow_step_warning(
    base_dir: Path,
    source: str,
    message: str,
    *,
    severity: str = "error",
    impact: str = "",
    filename: str = WORKFLOW_WARNINGS_FILE,
) -> Path:
    """寫入或附加一筆排程前置步驟異常至 workflow_step_warnings.json。"""
    warn_path = base_dir / filename
    entries: list[dict[str, str]] = []
    if warn_path.exists():
        try:
            raw = json.loads(warn_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                entries = [e for e in raw if isinstance(e, dict)]
        except (OSError, ValueError) as exc:
            logger.warning("既有 %s 無法解析，將重建：%s", warn_path, exc)
    entries.append(
        {
            "source": source,
            "severity": severity,
            "message": message,
            "impact": impact,
            "timestamp_tw": now_tw().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    warn_path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    return warn_path


def render_health_banner_html(
    issues: list[DataIssue] | list[dict[str, Any]],
    *,
    title: str = "⚠️ 資料缺漏與降級警示（本報表部分資料源異常）",
) -> str:
    """若存在資料異常，渲染醒目的 HTML 警示區塊供內嵌於 Email 報表頂部。"""
    if not issues:
        return ""

    norm: list[dict[str, str]] = []
    has_error = False
    for item in issues:
        if isinstance(item, DataIssue):
            d = item.to_dict()
        else:
            d = {
                "source": str(item.get("source", "unknown")),
                "severity": str(item.get("severity", "warning")),
                "message": str(item.get("message", "")),
                "impact": str(item.get("impact", "")),
            }
        if d["severity"] == "error":
            has_error = True
        norm.append(d)

    bg = "#fef2f2" if has_error else "#fffbeb"
    border = "#dc2626" if has_error else "#f59e0b"
    fg = "#991b1b" if has_error else "#92400e"

    items_html = []
    for d in norm[:12]:
        icon = "🔴" if d["severity"] == "error" else "🟡"
        src_esc = html.escape(d["source"])
        msg_esc = html.escape(d["message"])
        imp_esc = html.escape(d["impact"])
        imp_part = f" <span style=\"color:#475569;\">（影響：{imp_esc}）</span>" if imp_esc else ""
        items_html.append(
            f'<li style="margin:3px 0;">{icon} <strong>[{src_esc}]</strong> {msg_esc}{imp_part}</li>'
        )
    if len(norm) > 12:
        items_html.append(f'<li style="margin:3px 0;color:#475569;">… 其餘 {len(norm) - 12} 筆細節請參閱 JSON 摘要與 Actions 日誌。</li>')

    return (
        f'\n    <div style="padding:12px 20px; background-color:{bg}; border-bottom:2px solid {border}; color:{fg}; font-size:12px; line-height:1.55;">'
        f'\n      <div style="font-weight:700; margin-bottom:4px;">{html.escape(title)}（共 {len(norm)} 項）</div>'
        f'\n      <ul style="margin:2px 0 0 18px; padding:0;">'
        f'\n        {"".join(items_html)}'
        f"\n      </ul>"
        f"\n    </div>"
    )
