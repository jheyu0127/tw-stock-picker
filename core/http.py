"""高效能共用 HTTP 連線池與短效執行期快取（core/http.py）。

核心加速設計：
  1. HTTP Keep-Alive 連線池（pool_connections=32, pool_maxsize=32），免除每次請求重建 TCP/TLS 握手。
  2. 15 分鐘短效本機磁碟＋記憶體快取，讓同一排程依序執行 etf_tracker → exit_monitor → short_term_scanner 時
     完全共享 TWSE／TPEx／TDCC／除權息／0050 回應，不再重複下載（可設 TW_DISABLE_RUNTIME_CACHE=1 關閉）。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from core.config import CACHE_DIR, DEFAULT_HTTP_HEADERS

RUNTIME_CACHE_DIR = CACHE_DIR / "runtime_http"
DEFAULT_TTL_SEC = 900  # 15 分鐘內同一排程跨腳本共享結果

_MEM_LOCK = threading.Lock()
_MEM_CACHE: dict[str, tuple[float, Any]] = {}


def make_pooled_session(pool_size: int = 32) -> requests.Session:
    """建立支援高併發 Keep-Alive 的 requests.Session。"""
    sess = requests.Session()
    sess.headers.update(DEFAULT_HTTP_HEADERS)
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


HTTP_SESSION = make_pooled_session(32)
YF_SESSION = make_pooled_session(32)
FM_SESSION = make_pooled_session(24)


def _cache_disabled() -> bool:
    return os.environ.get("TW_DISABLE_RUNTIME_CACHE", "").strip().lower() in ("1", "true", "yes")


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]


def fetch_json(
    url: str,
    retries: int = 3,
    delay: float = 1.5,
    timeout: float = 20.0,
    ttl_sec: int = DEFAULT_TTL_SEC,
) -> Any:
    """帶連線池、自動重試與短效執行期快取的 JSON 抓取工具。"""
    use_cache = (ttl_sec > 0) and (not _cache_disabled())
    now = time.time()
    key = _cache_key(url) if use_cache else ""

    if use_cache:
        with _MEM_LOCK:
            hit = _MEM_CACHE.get(key)
            if hit is not None and (now - hit[0]) < ttl_sec:
                return hit[1]
        disk_path = RUNTIME_CACHE_DIR / f"{key}.json"
        try:
            if disk_path.exists() and (now - disk_path.stat().st_mtime) < ttl_sec:
                data = json.loads(disk_path.read_text(encoding="utf-8"))
                with _MEM_LOCK:
                    _MEM_CACHE[key] = (now, data)
                return data
        except Exception:
            pass

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = HTTP_SESSION.get(url, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if use_cache:
                with _MEM_LOCK:
                    _MEM_CACHE[key] = (time.time(), data)
                try:
                    RUNTIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    (RUNTIME_CACHE_DIR / f"{key}.json").write_text(
                        json.dumps(data, ensure_ascii=False), encoding="utf-8"
                    )
                except Exception:
                    pass
            return data
        except (requests.RequestException, ValueError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(delay)
    assert last_err is not None
    raise last_err


def fetch_text(
    url: str,
    timeout: float = 20.0,
    encoding: str | None = "utf-8-sig",
    ttl_sec: int = DEFAULT_TTL_SEC,
) -> str:
    """帶連線池與短效快取的純文字／CSV 抓取工具（供 TDCC OpenData 等大型文字表共享）。"""
    use_cache = (ttl_sec > 0) and (not _cache_disabled())
    now = time.time()
    key = _cache_key("TXT:" + url) if use_cache else ""

    if use_cache:
        with _MEM_LOCK:
            hit = _MEM_CACHE.get(key)
            if hit is not None and (now - hit[0]) < ttl_sec:
                return hit[1]
        disk_path = RUNTIME_CACHE_DIR / f"{key}.txt"
        try:
            if disk_path.exists() and (now - disk_path.stat().st_mtime) < ttl_sec:
                txt = disk_path.read_text(encoding="utf-8")
                with _MEM_LOCK:
                    _MEM_CACHE[key] = (now, txt)
                return txt
        except Exception:
            pass

    resp = HTTP_SESSION.get(url, timeout=timeout)
    resp.raise_for_status()
    if encoding:
        resp.encoding = encoding
    txt = resp.text
    if use_cache and txt:
        with _MEM_LOCK:
            _MEM_CACHE[key] = (time.time(), txt)
        try:
            RUNTIME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (RUNTIME_CACHE_DIR / f"{key}.txt").write_text(txt, encoding="utf-8")
        except Exception:
            pass
    return txt
