"""每月「實盤 vs 回測預期」偏差報告產生器（live_vs_backtest_report.py）。

用法：
  python live_vs_backtest_report.py
  python live_vs_backtest_report.py --month 2027-01 --output-dir reports
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from core.config import BASE_DIR, load_dotenv_file
from core.drift import (
    build_live_vs_backtest_report,
    render_drift_html,
    render_drift_markdown,
)
from core.logging_utils import get_logger

logger = get_logger("live_vs_backtest_report")


def generate_monthly_drift_report(
    base_dir: Path = BASE_DIR,
    output_dir: Path | None = None,
    report_month: str | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """產生月度實盤 vs 回測預期偏差報告（JSON / Markdown / HTML）。"""
    load_dotenv_file()
    report = build_live_vs_backtest_report(base_dir, report_month=report_month)
    out_dir = output_dir or (base_dir / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"live_vs_backtest_{report['report_month']}"
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    html_path = out_dir / f"{stem}.html"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_drift_markdown(report), encoding="utf-8")
    html_path.write_text(render_drift_html(report), encoding="utf-8")

    # 另寫一份最新指標檔供 workflow 寄信使用
    latest_html = out_dir / "live_vs_backtest_latest.html"
    latest_html.write_text(html_path.read_text(encoding="utf-8"), encoding="utf-8")

    logger.info(
        "已輸出月度偏差報告：%s、%s、%s（狀態=%s）",
        json_path.name,
        md_path.name,
        html_path.name,
        report["overall_status"],
    )
    return report, {
        "json": json_path,
        "md": md_path,
        "html": html_path,
        "latest_html": latest_html,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="產出每月「實盤 vs 回測預期」偏差報告")
    parser.add_argument("--month", default=None, help="指定報表月份（YYYY-MM，預設為台北當月）")
    parser.add_argument("--output-dir", default=None, help="輸出目錄（預設 reports/）")
    parser.add_argument("--strict-freeze", action="store_true", help="若偵測到 2027+ 鎖定參數漂移則以非零結束碼退出")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir) if args.output_dir else (BASE_DIR / "reports")
    report, paths = generate_monthly_drift_report(BASE_DIR, output_dir=out_dir, report_month=args.month)
    print(f"月份：{report['report_month']} ｜ 整體狀態：{report['overall_status']} ｜ 參數鎖定完好：{report['freeze_audit']['all_frozen_intact']}")
    print(f"輸出檔案：{paths['json']}、{paths['md']}、{paths['html']}")

    if args.strict_freeze and not report["freeze_audit"]["all_frozen_intact"]:
        logger.error("偵測到實盤策略參數偏離 2027+ 鎖定規格！")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
