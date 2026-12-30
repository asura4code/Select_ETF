# -*- coding: utf-8 -*-
"""Vectorized quantitative metrics, backtesting, historical merge, and export."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    BENCHMARK_TICKER,
    BUY_K_THRESHOLD,
    EXCEL_COLUMNS,
    EXCESS_RETURN_MIN,
    HEATED_K_THRESHOLD,
    K_THRESHOLD,
    MIN_TRADING_DAYS,
    SELL_K_THRESHOLD,
    market_from_symbol,
    strip_ticker_suffix,
)
from src.fetcher import DataSourceFatalError


def calc_dca_with_dividends(
    price_series: pd.Series, div_series: pd.Series
) -> Tuple[float, pd.Series]:
    """Simulate investing 1 TWD daily with cumulative cash dividends tracked."""
    close = pd.to_numeric(price_series, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    div = pd.to_numeric(div_series, errors="coerce").fillna(0.0).to_numpy(dtype=float)

    volumes = np.divide(1.0, close, out=np.zeros_like(close), where=close > 0)
    vol_ttl = np.cumsum(volumes)
    cum_dvd = np.cumsum(div * vol_ttl)
    cost = np.arange(1, len(close) + 1, dtype=float)
    ret_arr = (vol_ttl * close + cum_dvd) / cost - 1.0
    ret_series = pd.Series(ret_arr, index=price_series.index)
    return float(ret_arr[-1]), ret_series


def calc_taiwan_kd(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    n: int = 9,
    k_period: int = 3,
    d_period: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Taiwan-convention KD indicator (initial K=D=50, recursive smoothing)."""
    length = len(close)
    k_arr = np.full(length, np.nan, dtype=float)
    d_arr = np.full(length, np.nan, dtype=float)

    if length < n:
        return k_arr, d_arr

    rolling_max = pd.Series(high, dtype=float).rolling(window=n).max().to_numpy()
    rolling_min = pd.Series(low, dtype=float).rolling(window=n).min().to_numpy()
    denominator = rolling_max - rolling_min
    rsv = np.divide(
        (np.asarray(close, dtype=float) - rolling_min) * 100.0,
        denominator,
        out=np.full(length, 50.0, dtype=float),
        where=denominator != 0,
    )

    alpha_k = 1.0 / k_period
    alpha_d = 1.0 / d_period
    one_minus_k = 1.0 - alpha_k
    one_minus_d = 1.0 - alpha_d

    prev_k = 50.0
    prev_d = 50.0
    for i in range(n - 1, length):
        curr_k = one_minus_k * prev_k + alpha_k * rsv[i]
        curr_d = one_minus_d * prev_d + alpha_d * curr_k
        k_arr[i] = curr_k
        d_arr[i] = curr_d
        prev_k = curr_k
        prev_d = curr_d

    return k_arr, d_arr


def calc_bollinger_20(
    close: np.ndarray, window: int = 20
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 20-day SMA, population std (ddof=0), and lower Bollinger band without ta-lib."""
    s = pd.Series(close, dtype=float)
    ma20 = s.rolling(window=window).mean().to_numpy()
    # ddof=0 strictly matches numpy.std() used in the previous implementation
    std20 = s.rolling(window=window).std(ddof=0).to_numpy()
    lower_band = ma20 - 2.0 * std20
    return ma20, std20, lower_band


def run_overlapping_backtest(
    close: np.ndarray,
    dividend: np.ndarray,
    buy_signal: np.ndarray,
    sell_signal: np.ndarray,
) -> Optional[Dict[str, float]]:
    """Vectorized O(N) equivalent of the overlapping DCA-averaging trade backtest."""
    close_arr = np.asarray(close, dtype=float)
    div_arr = np.nan_to_num(np.asarray(dividend, dtype=float), nan=0.0)
    buy_arr = np.asarray(buy_signal, dtype=np.int64)
    sell_arr = np.asarray(sell_signal, dtype=np.int64)

    buy_idx = np.flatnonzero(buy_arr == 1)
    sell_idx = np.flatnonzero(sell_arr > 0)
    if buy_idx.size == 0 or sell_idx.size == 0:
        return None

    # Find first sell strictly AFTER each buy (matches index > buy_date)
    pos = np.searchsorted(sell_idx, buy_idx, side="right")
    valid = pos < sell_idx.size
    if not valid.any():
        return None

    starts = buy_idx[valid]
    ends = sell_idx[pos[valid]]

    # Prefix sums (length N + 1, index 0 = 0)
    buy_mask = (buy_arr == 1) & (close_arr > 0)
    vol_step = np.divide(
        buy_arr.astype(float),
        close_arr,
        out=np.zeros(len(close_arr), dtype=float),
        where=buy_mask,
    )
    prefix_vol = np.concatenate(([0.0], np.cumsum(vol_step)))
    prefix_buy = np.concatenate(([0], np.cumsum(buy_arr)))
    prefix_div = np.concatenate(([0.0], np.cumsum(div_arr)))
    prefix_div_vol = np.concatenate(([0.0], np.cumsum(div_arr * prefix_vol[1:])))

    vol_end = prefix_vol[ends + 1] - prefix_vol[starts]
    # Exact identity: sum_{k=s..e} div[k] * (prefix_vol[k+1] - prefix_vol[s])
    dvd_total = (prefix_div_vol[ends + 1] - prefix_div_vol[starts]) - (
        prefix_vol[starts] * (prefix_div[ends + 1] - prefix_div[starts])
    )
    buy_counts = prefix_buy[ends + 1] - prefix_buy[starts]

    positive_buys = buy_counts > 0
    if not positive_buys.any():
        return None

    starts = starts[positive_buys]
    ends = ends[positive_buys]
    vol_end = vol_end[positive_buys]
    dvd_total = dvd_total[positive_buys]
    buy_counts = buy_counts[positive_buys]

    rt_trades = (close_arr[ends] * vol_end + dvd_total) / buy_counts - 1.0
    durations = ends - starts + 1
    n_trades = int(rt_trades.size)

    win_rate = round(float(np.sum(rt_trades > 0)) / n_trades * 100.0, 2)
    tot_ret = round(float(np.sum(rt_trades)) * 100.0, 2)
    avg_ret = round(float(np.sum(rt_trades)) * 100.0 / n_trades, 2)
    max_ret = round(float(np.max(rt_trades)) * 100.0, 2)
    min_ret = round(float(np.min(rt_trades)) * 100.0, 2)
    tot_dur = int(np.sum(durations))

    return {
        "勝率(%)": win_rate,
        "總報酬率(%)": tot_ret,
        "進場次數": n_trades,
        "總進場期間": tot_dur,
        "平均報酬率(%)": avg_ret,
        "最大報酬率(%)": max_ret,
        "最小報酬率(%)": min_ret,
        "報酬差(%)": max_ret + min_ret,
        "平均持有期間": tot_dur / n_trades,
    }


def _compute_turnover_series(df_stock: pd.DataFrame) -> pd.Series:
    """Return actual daily trading turnover (TWD), using Amount with Close*Volume fallback."""
    close_vol = (
        pd.to_numeric(df_stock["Close"], errors="coerce")
        * pd.to_numeric(df_stock["Volume"], errors="coerce")
    )
    if "Amount" in df_stock.columns:
        amount = pd.to_numeric(df_stock["Amount"], errors="coerce")
        valid = amount.notna() & (amount > 0)
        return amount.where(valid, close_vol)
    return close_vol


def _get_beat_market_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean Series marking beat-market ETFs, specially including BENCHMARK_TICKER (0050.TW)."""
    if df is None or df.empty:
        return pd.Series(dtype=bool, index=df.index if df is not None else None)
    if "勝過大盤" in df.columns:
        return df["勝過大盤"].fillna(False).astype(bool) | (df.index == BENCHMARK_TICKER)

    mask = pd.Series(True, index=df.index, dtype=bool)
    if "評分" in df.columns:
        mask &= pd.to_numeric(df["評分"], errors="coerce") == 2
    else:
        mask &= False
    if "報酬差" in df.columns:
        mask &= pd.to_numeric(df["報酬差"], errors="coerce") >= EXCESS_RETURN_MIN
    else:
        mask &= False
    for col in ("成立以來報酬", "K值", "勝率(%)", "平均報酬率(%)"):
        if col in df.columns:
            mask &= pd.to_numeric(df[col], errors="coerce") > 0
    return (mask | (df.index == BENCHMARK_TICKER)).fillna(False)


def filter_screened_etfs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only beat-market ETFs plus the 0050.TW benchmark for Excel/Telegram outputs."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()
    screened_mask = _get_beat_market_mask(df) | (df.index == BENCHMARK_TICKER)
    return df.loc[screened_mask].copy()


def evaluate_etfs(
    all_data: Dict[str, pd.DataFrame],
    ticker_list: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate all valid ETFs vs 0050.TW, compute indicators/backtests/daily change, and tag beat-market ETFs."""
    if BENCHMARK_TICKER not in all_data:
        raise DataSourceFatalError(
            f"未能順利取得 {BENCHMARK_TICKER} 歷史資料，無法進行基準比較！"
        )

    base_df = all_data[BENCHMARK_TICKER]
    etf_list_records: List[Dict[str, Any]] = []
    score_dict: Dict[str, pd.Series] = {}

    for symbol in sorted(all_data.keys()):
        raw_df = all_data[symbol]
        t_df = raw_df[["Close", "Dividend"]].dropna(subset=["Close"])
        t_df = t_df[t_df["Close"] > 0]
        if len(t_df) < MIN_TRADING_DAYS:
            continue

        start_date = t_df.index[0]
        b_df = base_df.loc[base_df.index >= start_date, ["Close", "Dividend"]]
        common_idx = t_df.index.intersection(b_df.index)
        if len(common_idx) < MIN_TRADING_DAYS:
            continue

        t_prices = t_df.loc[common_idx, "Close"]
        t_divs = t_df.loc[common_idx, "Dividend"]
        b_prices = b_df.loc[common_idx, "Close"]
        b_divs = b_df.loc[common_idx, "Dividend"]

        rt, t_ret_series = calc_dca_with_dividends(t_prices, t_divs)
        rt_base, b_ret_series = calc_dca_with_dividends(b_prices, b_divs)

        score_col = np.where(t_ret_series.to_numpy() >= 0, 1, 0)
        score_col = np.where(
            t_ret_series.to_numpy() + 0.0001 >= b_ret_series.to_numpy(), 2, score_col
        )
        score_dict[symbol] = pd.Series(score_col, index=common_idx)

        # True 20-day average trading turnover (TWD) — fixes prior Volume-as-amount bug
        turnover_series = _compute_turnover_series(raw_df)
        avg_turnover_20d = float(turnover_series.dropna().tail(20).mean())
        tot_dvd = float(t_divs.sum())

        diff = rt - rt_base
        final_score = 0
        if rt >= 0:
            final_score = 2 if diff >= -0.0001 else 1

        etf_list_records.append(
            {
                "ticker": symbol,
                "成立以來報酬": rt,
                "同期大盤報酬": rt_base,
                "報酬差": diff,
                "累計配息": tot_dvd,
                "平均成交金額": avg_turnover_20d,
                "評分": final_score,
            }
        )

    if not etf_list_records:
        raise DataSourceFatalError("無任何有效 ETF 可進行報酬比較")

    etf_list = pd.DataFrame(etf_list_records).set_index("ticker")
    tech_records: List[Dict[str, Any]] = []
    backtest_records: List[Dict[str, Any]] = []

    for stock in etf_list.index:
        df_stock = all_data[stock]
        close = df_stock["Close"].to_numpy(dtype=float)
        high = df_stock["High"].to_numpy(dtype=float)
        low = df_stock["Low"].to_numpy(dtype=float)
        dividend = df_stock["Dividend"].fillna(0.0).to_numpy(dtype=float)
        turnover = _compute_turnover_series(df_stock).to_numpy(dtype=float)

        ma20, std20, lower_band = calc_bollinger_20(close, window=20)
        slowk, _ = calc_taiwan_kd(high, low, close, n=9, k_period=3, d_period=3)

        scores = (
            score_dict[stock].reindex(df_stock.index).fillna(0).to_numpy(dtype=float)
            if stock in score_dict
            else np.zeros(len(df_stock), dtype=float)
        )
        buy_signal = ((scores > 0) & (slowk < BUY_K_THRESHOLD)).astype(np.int64)
        sell_signal = (
            (slowk > SELL_K_THRESHOLD) | (close > (ma20 + 2.0 * std20))
        ).astype(np.int64)

        bt_stats = run_overlapping_backtest(close, dividend, buy_signal, sell_signal)
        if bt_stats is not None:
            bt_stats["index"] = stock
            backtest_records.append(bt_stats)

        daily_change = np.nan
        daily_change_pct = np.nan
        if (
            len(close) >= 2
            and np.isfinite(close[-1])
            and np.isfinite(close[-2])
            and close[-2] > 0
        ):
            daily_change = float(close[-1] - close[-2])
            daily_change_pct = float((close[-1] - close[-2]) / close[-2] * 100.0)

        last_turnover = turnover[-1] if np.isfinite(turnover[-1]) else 0.0
        tech_records.append(
            {
                "index": stock,
                "price": float(close[-1]),
                "單日漲跌": daily_change,
                "單日漲幅(%)": daily_change_pct,
                "20dma": float(ma20[-1]),
                "Lower_band": float(lower_band[-1]),
                "K值": float(slowk[-1]),
                "成交金額": float(last_turnover),
            }
        )

    tech = (
        pd.DataFrame(tech_records).set_index("index")
        if tech_records
        else pd.DataFrame(
            columns=[
                "price",
                "單日漲跌",
                "單日漲幅(%)",
                "20dma",
                "Lower_band",
                "K值",
                "成交金額",
            ]
        )
    )
    back_test = (
        pd.DataFrame(backtest_records).set_index("index")
        if backtest_records
        else pd.DataFrame(
            columns=[
                "勝率(%)",
                "總報酬率(%)",
                "進場次數",
                "總進場期間",
                "平均報酬率(%)",
                "最大報酬率(%)",
                "最小報酬率(%)",
                "報酬差(%)",
                "平均持有期間",
            ]
        )
    )

    all_df = pd.concat([etf_list, tech, back_test], axis=1)
    all_df["p_20dma"] = all_df["price"] / all_df["20dma"].replace(0, np.nan)
    all_df["p_Lower_band"] = all_df["price"] / all_df["Lower_band"].replace(0, np.nan)
    all_df["ticker"] = ticker_list.reindex(all_df.index)["證券名稱"]

    # Single clean annualized return calculation with safe division
    tot_ret_ratio = all_df["總報酬率(%)"] / 100.0 + 1.0
    duration = all_df["總進場期間"].replace(0, np.nan)
    positive_mask = (all_df["總報酬率(%)"] > 0) & duration.notna() & (tot_ret_ratio > 0)
    annualized = pd.Series(np.nan, index=all_df.index, dtype=float)
    annualized.loc[positive_mask] = (
        (tot_ret_ratio.loc[positive_mask] ** (365.0 / duration.loc[positive_mask]) - 1.0)
        * 100.0
    )
    all_df["年化報酬率"] = annualized.round(2)
    all_df["K值"] = pd.to_numeric(all_df["K值"], errors="coerce").round(2)
    all_df["單日漲幅(%)"] = pd.to_numeric(all_df["單日漲幅(%)"], errors="coerce").round(2)

    beat_criteria = (
        (all_df["成立以來報酬"] > 0)
        & (all_df["評分"] == 2)
        & (all_df["K值"] > 0)
        & (all_df["勝率(%)"] > 0)
        & (all_df["平均報酬率(%)"] > 0)
        & (all_df["報酬差"] >= EXCESS_RETURN_MIN)
    )
    all_df["勝過大盤"] = (beat_criteria | (all_df.index == BENCHMARK_TICKER)).fillna(False)

    result = all_df.sort_values(
        by=["平均報酬率(%)"], ascending=False, na_position="last"
    ).copy()
    print(
        f"全市場評估完成：共 {len(result)} 檔有效 ETF，"
        f"其中符合「勝大盤（≥ {EXCESS_RETURN_MIN * 100:.0f}%，含基準 0050）」共 {int(result['勝過大盤'].sum())} 檔"
    )

    return result


def merge_historical_state(
    result: pd.DataFrame,
    excel_path: str,
    today_str: str,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Preserve `首次加入日期` for screened ETFs and compute added/removed sets strictly among beat-market ETFs."""
    out = result.copy()
    out["首次加入日期"] = pd.Series(np.nan, index=out.index, dtype=object)

    curr_beat_mask = _get_beat_market_mask(out)
    screened_mask = curr_beat_mask | (out.index == BENCHMARK_TICKER)
    low_k_mask = screened_mask & (pd.to_numeric(out["K值"], errors="coerce") < K_THRESHOLD)
    out.loc[low_k_mask, "首次加入日期"] = today_str

    p_result: Optional[pd.DataFrame] = None
    insert_df = pd.DataFrame(columns=out.columns)
    remove_df = pd.DataFrame(columns=out.columns)

    excel_file = Path(excel_path)
    if excel_file.exists():
        try:
            p_result = pd.read_excel(excel_file, index_col=0).drop_duplicates()
            prev_beat_mask = _get_beat_market_mask(p_result)
            prev_screened_mask = prev_beat_mask | (p_result.index == BENCHMARK_TICKER)
            prev_low_k_idx = p_result.index[
                prev_screened_mask
                & (pd.to_numeric(p_result["K值"], errors="coerce") < K_THRESHOLD)
            ]
            keep_idx = out.index[low_k_mask].intersection(prev_low_k_idx)
            if len(keep_idx) > 0:
                out.loc[keep_idx, "首次加入日期"] = p_result.loc[
                    keep_idx, "首次加入日期"
                ]

            curr_beat = out[curr_beat_mask]
            prev_beat = p_result[prev_beat_mask]
            insert_idx = curr_beat.index.difference(prev_beat.index)
            remove_idx = prev_beat.index.difference(curr_beat.index)
            insert_df = curr_beat.loc[insert_idx].sort_index().copy()
            remove_df = prev_beat.loc[remove_idx].sort_index().copy()
        except Exception as exc:
            print(f"⚠️ 讀取歷史清單 {excel_path} 異常，將視為首次建立基準: {exc}")
            p_result = None

    return out, p_result, insert_df, remove_df


def _clean_number(value: Any, decimals: Optional[int] = None) -> Optional[float]:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, decimals) if decimals is not None else num


def _clean_int(value: Any) -> int:
    num = _clean_number(value)
    return int(round(num)) if num is not None else 0


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _serialize_item(code: str, row: pd.Series, added_set: set) -> Dict[str, Any]:
    k_val = _clean_number(row.get("K值"), 2)
    score = _clean_int(row.get("評分"))
    si_ret = _clean_number(row.get("成立以來報酬"), 6)
    excess_ret = _clean_number(row.get("報酬差"), 6)
    win_rate = _clean_number(row.get("勝率(%)"), 2)
    avg_ret = _clean_number(row.get("平均報酬率(%)"), 2)
    first_date = _clean_str(row.get("首次加入日期"))
    if len(first_date) >= 10:
        first_date = first_date[:10]

    is_benchmark = code == BENCHMARK_TICKER
    has_beat_col = "勝過大盤" in row.index and pd.notna(row.get("勝過大盤"))
    if has_beat_col:
        is_beat_market = bool(row.get("勝過大盤")) or is_benchmark
    else:
        is_beat_market = is_benchmark or (
            (si_ret is not None and si_ret > 0)
            and (score == 2)
            and (k_val is not None and k_val > 0)
            and (win_rate is not None and win_rate > 0)
            and (avg_ret is not None and avg_ret > 0)
            and (excess_ret is not None and excess_ret >= EXCESS_RETURN_MIN)
        )

    # 0050.TW is specially included in 勝大盤 and eligible for 布局 (is_value) when K < 50
    is_value = is_beat_market and (k_val is not None) and (k_val < K_THRESHOLD)
    is_heated = (k_val is not None) and (k_val >= HEATED_K_THRESHOLD)

    return {
        "code": code,
        "display_code": strip_ticker_suffix(code),
        "market": market_from_symbol(code),
        "name": _clean_str(row.get("ticker")),
        "price": _clean_number(row.get("price"), 2),
        "daily_change_pct": _clean_number(row.get("單日漲幅(%)"), 2),
        "daily_change": _clean_number(row.get("單日漲跌"), 2),
        "k": k_val,
        "score": score,
        "since_inception_return": si_ret,
        "benchmark_return": _clean_number(row.get("同期大盤報酬"), 6),
        "excess_return": excess_ret,
        "cumulative_dividend": _clean_number(row.get("累計配息"), 4),
        "avg_turnover_20d": _clean_number(row.get("平均成交金額"), 2),
        "latest_turnover": _clean_number(row.get("成交金額"), 2),
        "trades": _clean_int(row.get("進場次數")),
        "win_rate": win_rate,
        "avg_return": avg_ret,
        "total_return": _clean_number(row.get("總報酬率(%)"), 2),
        "annualized_return": _clean_number(row.get("年化報酬率"), 2),
        "max_return": _clean_number(row.get("最大報酬率(%)"), 2),
        "min_return": _clean_number(row.get("最小報酬率(%)"), 2),
        "return_spread": _clean_number(row.get("報酬差(%)"), 2),
        "total_hold_days": _clean_int(row.get("總進場期間")),
        "avg_hold_days": _clean_number(row.get("平均持有期間"), 2),
        "ma20": _clean_number(row.get("20dma"), 4),
        "lower_band": _clean_number(row.get("Lower_band"), 4),
        "price_to_ma20": _clean_number(row.get("p_20dma"), 6),
        "price_to_lower_band": _clean_number(row.get("p_Lower_band"), 6),
        "first_added_date": first_date or None,
        "is_beat_market": bool(is_beat_market),
        "is_value": bool(is_value),
        "is_heated": bool(is_heated),
        "is_new": code in added_set,
        "is_benchmark": is_benchmark,
    }


def _serialize_change_list(df_changes: Optional[pd.DataFrame]) -> List[Dict[str, str]]:
    if df_changes is None or df_changes.empty:
        return []
    entries: List[Dict[str, str]] = []
    for sym, row in df_changes.iterrows():
        code = str(sym).strip()
        entries.append(
            {
                "code": code,
                "display_code": strip_ticker_suffix(code),
                "name": _clean_str(row.get("ticker")),
            }
        )
    return entries


def build_frontend_payload(
    result: pd.DataFrame,
    insert_df: Optional[pd.DataFrame],
    remove_df: Optional[pd.DataFrame],
    *,
    updated_at_tw: str,
    market_date: str,
) -> Dict[str, Any]:
    """Build strict RFC-8259 JSON payload containing full-market ETFs for index.html."""
    added = _serialize_change_list(insert_df)
    removed = _serialize_change_list(remove_df)
    added_set = {item["code"] for item in added}

    items = [
        _serialize_item(str(sym).strip(), row, added_set)
        for sym, row in result.iterrows()
    ]

    qualified_items = [
        item for item in items if item["is_beat_market"] or item["is_benchmark"]
    ]
    beat_market_count = sum(1 for item in items if item["is_beat_market"])
    value_count = sum(1 for item in items if item["is_value"])
    heated_count = sum(1 for item in qualified_items if item["is_heated"])
    all_heated_count = sum(1 for item in items if item["is_heated"])
    ann_values = [
        item["annualized_return"]
        for item in qualified_items
        if item["annualized_return"] is not None
    ]
    avg_ann = round(sum(ann_values) / len(ann_values), 2) if ann_values else None
    benchmark = next((item for item in items if item["is_benchmark"]), None)

    return {
        "meta": {
            "schema_version": 2,
            "updated_at_tw": updated_at_tw,
            "market_date": market_date,
            "total_count": len(items),
            "qualified_count": len(qualified_items),
            "beat_market_count": beat_market_count,
            "value_count": value_count,
            "heated_count": heated_count,
            "all_heated_count": all_heated_count,
            "avg_annualized_return": avg_ann,
            "rules": {
                "k_threshold": K_THRESHOLD,
                "heated_k_threshold": HEATED_K_THRESHOLD,
                "excess_return_min": EXCESS_RETURN_MIN,
                "benchmark": strip_ticker_suffix(BENCHMARK_TICKER),
                "turnover_unit": "TWD",
            },
            "benchmark_0050": benchmark,
            "added": added,
            "removed": removed,
        },
        "items": items,
    }


def export_outputs(
    result: pd.DataFrame,
    excel_path: str,
    json_path: str,
    *,
    insert_df: Optional[pd.DataFrame],
    remove_df: Optional[pd.DataFrame],
    updated_at_tw: str,
    market_date: str,
) -> Dict[str, Any]:
    """Write screened-only Excel file (Option A) and full-market frontend JSON snapshot."""
    screened_df = filter_screened_etfs(result)
    screened_df[EXCEL_COLUMNS].to_excel(excel_path)

    payload = build_frontend_payload(
        result,
        insert_df,
        remove_df,
        updated_at_tw=updated_at_tw,
        market_date=market_date,
    )
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload
