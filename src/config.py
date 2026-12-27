# -*- coding: utf-8 -*-
"""Centralized configuration, constants, and shared helpers for Select_ETF."""

import datetime as dt
import os
import re

# Taiwan Standard Time (UTC+8)
TZ_TAIPEI = dt.timezone(dt.timedelta(hours=8))

# Screening & strategy parameters
DAY_BEGIN = "1980-01-01"
K_THRESHOLD = 50.0
HEATED_K_THRESHOLD = 85.0
BUY_K_THRESHOLD = 40.0
SELL_K_THRESHOLD = 70.0
EXCESS_RETURN_MIN = 0.1
MIN_TRADING_DAYS = 20
BENCHMARK_TICKER = "0050.TW"
ANOMALY_DROP_DATES = ("2025-09-29",)

# Concurrency & rate-limit pacing
MAX_WORKERS = 6
FINMIND_MIN_INTERVAL = 0.12
YAHOO_MIN_INTERVAL = 0.10
HTTP_TIMEOUT = 15
MIN_EXPECTED_ETFS = 10

# Output paths & public URLs
EXCEL_FILE = "ETF動態清單.xlsx"
JSON_OUTPUT_FILE = "data/etf_latest.json"
DEFAULT_DASHBOARD_URL = os.getenv(
    "WEB_DASHBOARD_URL",
    "https://asura4code.github.io/Select_ETF/",
)
DEFAULT_ACTIONS_URL = os.getenv(
    "ACTIONS_WORKFLOW_URL",
    "https://github.com/asura4code/Select_ETF/actions/workflows/run_etf.yml",
)

# Exact 25-column schema (index is ETF code with .TW/.TWO suffix)
EXCEL_COLUMNS = [
    "ticker",
    "成立以來報酬",
    "同期大盤報酬",
    "price",
    "K值",
    "進場次數",
    "勝率(%)",
    "平均報酬率(%)",
    "平均持有期間",
    "平均成交金額",
    "首次加入日期",
    "評分",
    "最大報酬率(%)",
    "最小報酬率(%)",
    "報酬差(%)",
    "年化報酬率",
    "報酬差",
    "累計配息",
    "總報酬率(%)",
    "總進場期間",
    "p_20dma",
    "p_Lower_band",
    "20dma",
    "Lower_band",
    "成交金額",
]

# Historical Taiwan ETF splits / reverse splits: {ticker: [(effective_date, ratio)]}
ETF_SPLITS_MAP = {
    # 1. 元大台灣50: 2025/06/18 起 1 拆 4
    "0050.TW": [
        ("2025-06-18", 4.0),
    ],
    # 2. 國泰臺灣加權正2: 2025/06/11 起 1 拆 7
    "00663L.TW": [
        ("2025-06-11", 7.0),
    ],
    # 3. 富邦科技 (小台積): 2025/11/26 起 1 拆 7
    "0052.TW": [
        ("2025-11-26", 7.0),
    ],
    # 4. 元大台灣50正2: 2026 年 1 拆 22
    "00631L.TW": [
        ("2026-03-31", 22.0),
    ],
    "00685L.TW": [
        ("2026-07-07", 24.0),
    ],
    # 5. 反向 ETF 反分割系列
    "00632R.TW": [
        ("2024-12-11", 1.0 / 7.0),  # 7 股併 1 股
    ],
    "00676R.TW": [
        ("2025-02-19", 1.0 / 6.0),  # 6 股併 1 股
    ],
    "00674R.TW": [
        ("2026-04-22", 0.2),  # 5 股併 1 股
    ],
}

# Data source endpoints
TWSE_OPEN_DATA_URL = (
    "https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data"
)
TPEX_JSON_URL = (
    "https://www.tpex.org.tw/web/stock/aftertrading/daily_close_quotes/"
    "stk_quote_result.php?l=zh-tw&o=json"
)
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Referer": (
        "https://www.tpex.org.tw/web/stock/aftertrading/"
        "daily_close_quotes/stk_quote.php?l=zh-tw"
    ),
}

_SUFFIX_RE = re.compile(r"\.TWO?$")


def taipei_now() -> dt.datetime:
    """Return current timezone-aware datetime in Asia/Taipei (UTC+8)."""
    return dt.datetime.now(TZ_TAIPEI)


def taipei_today_str() -> str:
    """Return current date string (YYYY-MM-DD) in Asia/Taipei."""
    return taipei_now().strftime("%Y-%m-%d")


def taipei_tomorrow_str() -> str:
    """Return next day date string (YYYY-MM-DD) in Asia/Taipei for inclusive API ranges."""
    return (taipei_now() + dt.timedelta(days=1)).strftime("%Y-%m-%d")


def strip_ticker_suffix(symbol: str) -> str:
    """Remove trailing .TW or .TWO suffix for cleaner display."""
    return _SUFFIX_RE.sub("", str(symbol).strip())


def market_from_symbol(symbol: str) -> str:
    """Infer market code ('TPEx' or 'TWSE') from ticker suffix."""
    return "TPEx" if str(symbol).strip().endswith(".TWO") else "TWSE"
