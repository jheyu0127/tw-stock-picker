"""統一日誌工具（core/logging_utils.py）。

確保所有模組以一致的台北時間格式輸出結構化日誌，杜絕靜默吞掉例外。
可選透過環境變數 `TW_PICKER_LOG_LEVEL` 與 `TW_PICKER_LOG_FILE` 控制等級與檔案輸出。
"""
from __future__ import annotations

import datetime
import logging
import os
import sys
from pathlib import Path

from core.config import TW_TZ


class _TaipeiFormatter(logging.Formatter):
    """以台北時間（UTC+8）格式化日誌時間戳。"""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:  # noqa: N802
        dt = datetime.datetime.fromtimestamp(record.created, tz=TW_TZ)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S")


def get_logger(name: str) -> logging.Logger:
    """取得已初始化之 logger（避免重複掛載 handler）。"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.environ.get("TW_PICKER_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    fmt = _TaipeiFormatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    log_file = os.environ.get("TW_PICKER_LOG_FILE", "").strip()
    if log_file:
        try:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)
        except OSError as exc:
            stream_handler.stream.write(f"[logging_utils] 無法開啟日誌檔 {log_file}: {exc}\n")

    logger.propagate = False
    return logger
