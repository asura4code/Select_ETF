# -*- coding: utf-8 -*-
"""Main entrypoint for daily Taiwan ETF screening, export, and Telegram notification."""

import argparse
import json
import os
import sys
import time
import warnings
from typing import Optional

from FinMind.data import DataLoader
from loguru import logger

from src.config import (
    BENCHMARK_TICKER,
    DAY_BEGIN,
    EXCEL_FILE,
    JSON_OUTPUT_FILE,
    MIN_EXPECTED_ETFS,
    taipei_now,
    taipei_today_str,
    taipei_tomorrow_str,
)
from src.fetcher import (
    DataSourceFatalError,
    MarketListFetchError,
    create_http_session,
    fetch_all_etf_data,
    fetch_all_etf_tickers,
)
from src.metrics import (
    evaluate_etfs,
    export_outputs,
    filter_screened_etfs,
    merge_historical_state,
)
from src.notifier import (
    build_daily_messages,
    build_dashboard_keyboard,
    build_failure_alert_message,
    build_failure_keyboard,
    send_telegram_chunks,
    send_telegram_message,
)

warnings.filterwarnings("ignore")

# Suppress verbose FinMind debug/info output
logger.remove()
logger.add(sys.stderr, level="WARNING")


def _notify_failure(
    today_str: str,
    stage: str,
    reason: str,
    *,
    dry_run_tg: bool,
) -> None:
    alert_text = build_failure_alert_message(today_str, stage, reason)
    keyboard = build_failure_keyboard()
    if dry_run_tg:
        print("\n[DRY-RUN Telegram 異常提醒]")
        print(alert_text)
        print("Keyboard:", json.dumps(keyboard, ensure_ascii=False))
        return

    send_telegram_message(
        os.getenv("TG_BOT_TOKEN"),
        os.getenv("TG_CHAT_ID"),
        alert_text,
        reply_markup=keyboard,
    )


def _init_finmind_loader() -> DataLoader:
    dl = DataLoader()
    token = os.getenv("FM_DL_TOKEN")
    if token:
        dl.login_by_token(api_token=token)
    else:
        print("⚠️ 未偵測到 FM_DL_TOKEN，將以匿名模式存取 FinMind（限額較低）")
    return dl


def run_pipeline(dry_run_tg: bool = False) -> int:
    """Execute end-to-end ETF screening pipeline; return 0 on success, 1 on failure."""
    start_time = time.time()
    now_tw = taipei_now()
    today_str = now_tw.strftime("%Y-%m-%d")
    updated_at_tw = now_tw.strftime("%Y-%m-%d %H:%M")
    day_end = taipei_tomorrow_str()

    stage = "初始化"
    try:
        stage = "抓取 TWSE/TPEx 上市櫃 ETF 清單"
        with create_http_session() as session:
            ticker_list = fetch_all_etf_tickers(session)

        stock_list = ticker_list.index.tolist()
        if BENCHMARK_TICKER not in stock_list:
            stock_list.append(BENCHMARK_TICKER)

        stage = "下載 ETF 歷史行情與配息"
        dl = _init_finmind_loader()
        print(
            f"開始併發下載 {len(stock_list)} 檔標的歷史行情 (FinMind) 與配息 (Yahoo Chart API)..."
        )
        all_data = fetch_all_etf_data(
            dl,
            stock_list,
            start_date=DAY_BEGIN,
            end_date=day_end,
        )
        print(
            f"下載完成，共成功取得 {len(all_data)} 檔資料，"
            f"耗時：{(time.time() - start_time):.1f} 秒"
        )

        if len(all_data) < MIN_EXPECTED_ETFS:
            raise DataSourceFatalError(
                f"成功下載檔數過少（僅 {len(all_data)} 檔，門檻 {MIN_EXPECTED_ETFS} 檔），疑為上游 API 異常或限流"
            )

        stage = "量化績效評估與回測運算"
        t_eval = time.time()
        result = evaluate_etfs(all_data, ticker_list)
        print(f"績效比較與向量化回測耗時：{(time.time() - t_eval):.2f} 秒")

        market_date = str(all_data[BENCHMARK_TICKER].index[-1])

        stage = "比對歷史清單與輸出檔案"
        result, _, insert_df, remove_df = merge_historical_state(
            result, EXCEL_FILE, today_str
        )
        export_outputs(
            result,
            EXCEL_FILE,
            JSON_OUTPUT_FILE,
            insert_df=insert_df,
            remove_df=remove_df,
            updated_at_tw=updated_at_tw,
            market_date=market_date,
        )
        print(
            f"ETF 模型全部運算與輸出完成，總耗時：{(time.time() - start_time):.1f} 秒"
        )
    except MarketListFetchError as exc:
        print(f"❌ {exc}")
        _notify_failure(today_str, stage, str(exc), dry_run_tg=dry_run_tg)
        return 1
    except DataSourceFatalError as exc:
        print(f"❌ {exc}")
        _notify_failure(today_str, stage, str(exc), dry_run_tg=dry_run_tg)
        return 1
    except Exception as exc:
        print(f"❌ 執行階段「{stage}」發生未預期錯誤: {exc}")
        _notify_failure(today_str, stage, str(exc), dry_run_tg=dry_run_tg)
        return 1

    screened_result = filter_screened_etfs(result)
    messages = build_daily_messages(screened_result, insert_df, remove_df, today_str)
    keyboard = build_dashboard_keyboard()

    if dry_run_tg:
        print(f"\n[DRY-RUN Telegram 推播共 {len(messages)} 則]")
        for i, msg in enumerate(messages, start=1):
            print(f"--- Message {i} ({len(msg)} chars) ---")
            print(msg)
        print("Keyboard:", json.dumps(keyboard, ensure_ascii=False))
        return 0

    ok = send_telegram_chunks(
        os.getenv("TG_BOT_TOKEN"),
        os.getenv("TG_CHAT_ID"),
        messages,
        reply_markup=keyboard,
    )
    return 0 if ok else 1


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="台股 ETF 動態篩選、回測與 Telegram 推播"
    )
    parser.add_argument(
        "--dry-run-tg",
        action="store_true",
        help="僅輸出 Telegram 訊息內容與按鈕設定，不實際發送",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    args = parse_args(argv)
    return run_pipeline(dry_run_tg=args.dry_run_tg)


if __name__ == "__main__":
    sys.exit(main())
