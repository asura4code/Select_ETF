# -*- coding: utf-8 -*-
"""Market ticker listing, concurrent price/dividend fetching, and split adjustment."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import io
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from src.config import (
    ANOMALY_DROP_DATES,
    ETF_SPLITS_MAP,
    FINMIND_MIN_INTERVAL,
    HTTP_TIMEOUT,
    MAX_WORKERS,
    MIN_TRADING_DAYS,
    REQUEST_HEADERS,
    TPEX_JSON_URL,
    TWSE_OPEN_DATA_URL,
    TZ_TAIPEI,
    YAHOO_CHART_URL,
    YAHOO_MIN_INTERVAL,
    taipei_tomorrow_str,
)


class MarketListFetchError(RuntimeError):
    """Raised when TWSE and/or TPEx ETF list retrieval fails or returns empty data."""

    def __init__(self, failed_sources: List[str], detail: str):
        self.failed_sources = list(failed_sources)
        self.detail = detail
        super().__init__(
            f"市場清單擷取失敗（{', '.join(self.failed_sources)}）：{detail}"
        )


class DataSourceFatalError(RuntimeError):
    """Raised when core market data required for screening is unavailable."""


class RateLimiter:
    """Thread-safe minimum-interval rate limiter using monotonic clock."""

    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, float(min_interval))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next_allowed - now
            if sleep_for > 0:
                self._next_allowed += self.min_interval
            else:
                self._next_allowed = now + self.min_interval
                sleep_for = 0.0
        if sleep_for > 0:
            time.sleep(sleep_for)


def create_http_session() -> requests.Session:
    """Create a requests Session configured with HTTP connection pooling and headers."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(REQUEST_HEADERS)
    return session


def apply_split_adjustment(df_price: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Backward-adjust OHLC, Volume, and Dividend for known ETF splits/reverse splits.

    Note: Trading turnover (`Amount` / Trading_money) is intentionally NOT scaled
    because Price * Volume is invariant under splits: (P / r) * (V * r) = P * V.
    """
    if ticker not in ETF_SPLITS_MAP or df_price is None or df_price.empty:
        return df_price

    df_out = df_price.copy()
    price_cols = [
        col for col in ("Open", "High", "Low", "Close") if col in df_out.columns
    ]
    events = sorted(ETF_SPLITS_MAP[ticker], key=lambda item: item[0])

    for split_date, ratio in events:
        if ratio <= 0 or ratio == 1.0:
            continue

        mask = df_out.index < split_date
        if not mask.any():
            continue

        if price_cols:
            df_out.loc[mask, price_cols] = df_out.loc[mask, price_cols] / ratio
        if "Volume" in df_out.columns:
            df_out.loc[mask, "Volume"] = df_out.loc[mask, "Volume"] * ratio
        if "Dividend" in df_out.columns:
            df_out.loc[mask, "Dividend"] = df_out.loc[mask, "Dividend"] / ratio

    return df_out


def fetch_twse_etf_list(
    session: requests.Session,
    max_retries: int = 3,
    timeout: int = 20,
) -> List[Dict[str, str]]:
    """Fetch listed ETFs (code prefix '00') from TWSE OpenData CSV."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = session.get(TWSE_OPEN_DATA_URL, timeout=timeout)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            df_twse = pd.read_csv(io.StringIO(resp.text))
            code_cols = [c for c in df_twse.columns if "代號" in str(c)]
            name_cols = [c for c in df_twse.columns if "名稱" in str(c)]
            if not code_cols or not name_cols:
                raise ValueError("TWSE CSV 缺少必要欄位（代號／名稱）")

            code_col, name_col = code_cols[0], name_cols[0]
            etf_list: List[Dict[str, str]] = []
            for code_raw, name_raw in zip(df_twse[code_col], df_twse[name_col]):
                code = str(code_raw).replace('"', "").strip()
                name = str(name_raw).replace('"', "").strip()
                if code.startswith("00"):
                    etf_list.append({"證券代號": f"{code}.TW", "證券名稱": name})

            if not etf_list:
                raise ValueError("TWSE 回傳 0 檔 00 開頭 ETF")
            return etf_list
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"TWSE 擷取失敗（重試 {max_retries} 次）: {last_err}")


def fetch_tpex_etf_list(
    session: requests.Session,
    max_retries: int = 3,
    timeout: int = 20,
) -> List[Dict[str, str]]:
    """Fetch OTC ETFs (code prefix '00') from TPEx daily close quotes JSON."""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = session.get(TPEX_JSON_URL, timeout=timeout)
            resp.raise_for_status()
            tpex_data = resp.json()

            rows = tpex_data.get("aaData", [])
            if not rows and isinstance(tpex_data.get("tables"), list) and tpex_data["tables"]:
                rows = tpex_data["tables"][0].get("data", [])

            etf_list: List[Dict[str, str]] = []
            for item in rows:
                if not item or len(item) < 2:
                    continue
                code = str(item[0]).strip()
                name = str(item[1]).strip()
                if code.startswith("00"):
                    etf_list.append({"證券代號": f"{code}.TWO", "證券名稱": name})

            if not etf_list:
                raise ValueError("TPEx 回傳 0 檔 00 開頭 ETF")
            return etf_list
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1:
                time.sleep(2**attempt)

    raise RuntimeError(f"TPEx 擷取失敗（重試 {max_retries} 次）: {last_err}")


def fetch_all_etf_tickers(session: requests.Session) -> pd.DataFrame:
    """Fetch both TWSE and TPEx ETF lists; abort if either market fails."""
    failed_sources: List[str] = []
    errors: List[str] = []
    twse_list: List[Dict[str, str]] = []
    tpex_list: List[Dict[str, str]] = []

    print("正在取得上市 ETF 清單 (TWSE)...")
    try:
        twse_list = fetch_twse_etf_list(session)
        print(f"成功取得上市 ETF: {len(twse_list)} 檔")
    except Exception as exc:
        failed_sources.append("TWSE")
        errors.append(str(exc))
        print(f"上市 ETF 擷取異常: {exc}")

    print("正在取得上櫃 ETF 清單 (TPEx)...")
    try:
        tpex_list = fetch_tpex_etf_list(session)
        print(f"成功取得上櫃 ETF: {len(tpex_list)} 檔")
    except Exception as exc:
        failed_sources.append("TPEx")
        errors.append(str(exc))
        print(f"上櫃 ETF 擷取異常: {exc}")

    if failed_sources:
        raise MarketListFetchError(failed_sources, "；".join(errors))

    df_result = pd.DataFrame(twse_list + tpex_list)
    df_result = (
        df_result.drop_duplicates(subset=["證券代號"])
        .sort_values(by="證券代號")
        .reset_index(drop=True)
    )
    return df_result.set_index("證券代號", inplace=False)


def _date_to_utc_epoch(date_str: str) -> int:
    parsed = dt.datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=TZ_TAIPEI)
    return int(parsed.timestamp())


def fetch_yahoo_dividends(
    ticker: str,
    session: requests.Session,
    start_date: str = "2009-01-01",
    end_date: Optional[str] = None,
    rate_limiter: Optional[RateLimiter] = None,
    max_retries: int = 3,
    timeout: int = 12,
) -> Dict[str, float]:
    """Fetch historical dividend events via Yahoo Finance v8 Chart API."""
    if end_date is None:
        end_date = taipei_tomorrow_str()

    params = {
        "period1": _date_to_utc_epoch(start_date),
        "period2": _date_to_utc_epoch(end_date),
        "interval": "1d",
        "events": "div",
    }
    url = YAHOO_CHART_URL.format(ticker=ticker)

    for attempt in range(max_retries):
        try:
            if rate_limiter is not None:
                rate_limiter.wait()
            resp = session.get(
                url,
                params=params,
                headers={"Accept": "application/json"},
                timeout=timeout,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < max_retries - 1:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else float(2**attempt)
                    time.sleep(min(delay, 15.0))
                    continue
                return {}
            if resp.status_code != 200:
                return {}

            data = resp.json()
            chart = data.get("chart", {}).get("result")
            if not chart:
                return {}

            div_events = chart[0].get("events", {}).get("dividends", {})
            div_dict: Dict[str, float] = {}
            for event in div_events.values():
                ts = event.get("date")
                if ts is None:
                    continue
                d_str = dt.datetime.fromtimestamp(ts, tz=TZ_TAIPEI).strftime("%Y-%m-%d")
                div_dict[d_str] = float(event.get("amount", 0.0) or 0.0)
            return div_dict
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(float(2**attempt))
            else:
                return {}

    return {}


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(token in msg for token in ("402", "429", "quota", "rate limit", "too many requests"))


def _normalize_price_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    df_price = df_raw.rename(
        columns={
            "date": "Date",
            "open": "Open",
            "max": "High",
            "min": "Low",
            "close": "Close",
            "Trading_Volume": "Volume",
            "Trading_money": "Amount",
        }
    )
    df_price["Date"] = pd.to_datetime(df_price["Date"]).dt.strftime("%Y-%m-%d")
    df_price = df_price.set_index("Date").sort_index()

    for col in ("Open", "High", "Low", "Close", "Volume", "Amount"):
        if col in df_price.columns:
            df_price[col] = pd.to_numeric(df_price[col], errors="coerce")

    df_price = df_price.dropna(subset=["Close"])
    df_price = df_price[~df_price.index.duplicated(keep="last")]

    # Ensure Amount holds actual trading turnover (TWD), falling back to Close * Volume
    if "Volume" in df_price.columns:
        fallback_amount = df_price["Close"] * df_price["Volume"]
        if "Amount" in df_price.columns:
            invalid_amt = df_price["Amount"].isna() | (df_price["Amount"] <= 0)
            df_price["Amount"] = np.where(
                invalid_amt, fallback_amount, df_price["Amount"]
            )
        else:
            df_price["Amount"] = fallback_amount

    return df_price


def fetch_etf_data(
    dl,
    ticker: str,
    session: requests.Session,
    start_date: str = "2009-01-01",
    end_date: Optional[str] = None,
    max_retries: int = 3,
    finmind_limiter: Optional[RateLimiter] = None,
    yahoo_limiter: Optional[RateLimiter] = None,
) -> Optional[pd.DataFrame]:
    """Fetch daily OHLCVA from FinMind and dividends from Yahoo Chart API."""
    if end_date is None:
        end_date = taipei_tomorrow_str()

    stock_id = ticker.split(".")[0]
    df_raw: Optional[pd.DataFrame] = None

    for attempt in range(max_retries):
        try:
            if finmind_limiter is not None:
                finmind_limiter.wait()
            df_raw = dl.taiwan_stock_daily(
                stock_id=stock_id, start_date=start_date, end_date=end_date
            )
            # Valid response with fewer than MIN_TRADING_DAYS (e.g., new ETF) — do NOT waste retries
            if df_raw is not None:
                if df_raw.empty or len(df_raw) < MIN_TRADING_DAYS:
                    return None
                break
            if attempt < max_retries - 1:
                time.sleep(0.5 * (attempt + 1))
        except Exception as exc:
            if _is_quota_error(exc):
                print(f"⚠️ FinMind 配額/限流異常 ({ticker})，中止重試: {exc}")
                return None
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
            else:
                return None

    if df_raw is None or df_raw.empty:
        return None

    df_price = _normalize_price_df(df_raw)
    if len(df_price) < MIN_TRADING_DAYS:
        return None

    div_map = fetch_yahoo_dividends(
        ticker,
        session=session,
        start_date=start_date,
        end_date=end_date,
        rate_limiter=yahoo_limiter,
    )
    df_price["Dividend"] = df_price.index.map(div_map).fillna(0.0).astype(float)

    df_price = apply_split_adjustment(df_price, ticker)

    drop_dates = [d for d in ANOMALY_DROP_DATES if d in df_price.index]
    if drop_dates:
        df_price = df_price.drop(drop_dates)

    return df_price if len(df_price) >= MIN_TRADING_DAYS else None


def fetch_all_etf_data(
    dl,
    stock_list: List[str],
    start_date: str,
    end_date: str,
    max_workers: int = MAX_WORKERS,
) -> Dict[str, pd.DataFrame]:
    """Concurrently fetch all ETFs using thread-local HTTP sessions and rate limiters."""
    finmind_limiter = RateLimiter(FINMIND_MIN_INTERVAL)
    yahoo_limiter = RateLimiter(YAHOO_MIN_INTERVAL)
    thread_local = threading.local()
    created_sessions: List[requests.Session] = []
    sessions_lock = threading.Lock()

    def get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = create_http_session()
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    def worker(symbol: str):
        return symbol, fetch_etf_data(
            dl,
            symbol,
            session=get_session(),
            start_date=start_date,
            end_date=end_date,
            finmind_limiter=finmind_limiter,
            yahoo_limiter=yahoo_limiter,
        )

    all_data: Dict[str, pd.DataFrame] = {}
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(worker, sym) for sym in stock_list]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="下載行情"):
                sym, df_s = fut.result()
                if df_s is not None and len(df_s) >= MIN_TRADING_DAYS:
                    all_data[sym] = df_s
    finally:
        for sess in created_sessions:
            sess.close()

    return all_data
