# -*- coding: utf-8 -*-
"""Telegram Bot formatting (Template B compact style), chunking, alerts, and delivery."""

import html
import math
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import requests

from src.config import (
    BENCHMARK_TICKER,
    DEFAULT_ACTIONS_URL,
    DEFAULT_DASHBOARD_URL,
    EXCESS_RETURN_MIN,
    HEATED_K_THRESHOLD,
    K_THRESHOLD,
    strip_ticker_suffix,
)

TELEGRAM_MAX_LEN = 4096
DIVIDER = "━━━━━━━━━━━━"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=False)


def _is_valid_num(value: Any) -> bool:
    if value is None:
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return not (math.isnan(num) or math.isinf(num))


def _format_int_pct(value: Any) -> str:
    if not _is_valid_num(value):
        return "-"
    return f"{round(float(value))}%"


def _format_price(value: Any) -> str:
    if not _is_valid_num(value):
        return "-"
    return f"${float(value):.2f}"


def _format_k(value: Any) -> str:
    if not _is_valid_num(value):
        return "-"
    return f"{float(value):.1f}"


def _format_turnover_short(value: Any) -> str:
    if not _is_valid_num(value):
        return "-"
    num = float(value)
    if num >= 1e8:
        return f"{num / 1e8:.1f}億"
    if num >= 1e4:
        return f"{round(num / 1e4):,}萬"
    return f"{round(num):,}"


def _format_excess_pct(value: Any) -> str:
    if not _is_valid_num(value):
        return "-"
    pct = float(value) * 100.0
    if pct > 0:
        return f"+{pct:.1f}%"
    return f"{pct:.1f}%"


def _format_item_lines_value(sym: str, row: pd.Series) -> str:
    clean_code = _esc(strip_ticker_suffix(sym))
    name = _esc(row.get("ticker", ""))
    price = _format_price(row.get("price"))
    k_val = _format_k(row.get("K值"))
    ann = _format_int_pct(row.get("年化報酬率"))
    win = _format_int_pct(row.get("勝率(%)"))
    amt = _format_turnover_short(row.get("平均成交金額"))
    return (
        f"• <code>{clean_code}</code> <b>{name}</b>  <code>{price}</code>\n"
        f"  K <code>{k_val}</code> · 年化 <b>{ann}</b> · 勝率 <code>{win}</code> · 均額 <code>{amt}</code>"
    )


def _format_item_lines_heated(sym: str, row: pd.Series) -> str:
    clean_code = _esc(strip_ticker_suffix(sym))
    name = _esc(row.get("ticker", ""))
    price = _format_price(row.get("price"))
    k_val = _format_k(row.get("K值"))
    ann = _format_int_pct(row.get("年化報酬率"))
    win = _format_int_pct(row.get("勝率(%)"))
    excess = _format_excess_pct(row.get("報酬差"))
    return (
        f"• <code>{clean_code}</code> <b>{name}</b>  <code>{price}</code>\n"
        f"  K <code>{k_val}</code> · 年化 <b>{ann}</b> · 勝率 <code>{win}</code> · <code>{excess}</code>"
    )


def _chunk_blocks(blocks: List[str], max_len: int = TELEGRAM_MAX_LEN) -> List[str]:
    """Pack atomic text blocks into messages each strictly <= max_len characters."""
    chunks: List[str] = []
    current = ""

    for block in blocks:
        if not block:
            continue
        candidate = f"{current}\n{block}" if current else block
        if len(candidate) <= max_len:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = ""

        # If a single block exceeds max_len, split safely by line
        if len(block) <= max_len:
            current = block
        else:
            part = ""
            for line in block.split("\n"):
                line_cand = f"{part}\n{line}" if part else line
                if len(line_cand) <= max_len:
                    part = line_cand
                else:
                    if part:
                        chunks.append(part)
                    part = line[:max_len]
            current = part

    if current:
        chunks.append(current)

    return chunks


def build_daily_messages(
    result: pd.DataFrame,
    insert_df: Optional[pd.DataFrame],
    remove_df: Optional[pd.DataFrame],
    today_str: str,
    max_len: int = TELEGRAM_MAX_LEN,
) -> List[str]:
    """Build compact Template B Telegram HTML message(s), safely chunked <= max_len."""
    if "勝過大盤" in result.columns:
        scoped_df = result[
            result["勝過大盤"].fillna(False).astype(bool)
            | (result.index == BENCHMARK_TICKER)
        ]
    else:
        scoped_df = result

    beat_or_bench = (
        ((scoped_df["評分"] == 2) & (scoped_df["報酬差"] >= EXCESS_RETURN_MIN))
        | (scoped_df.index == BENCHMARK_TICKER)
    )
    win_base_df = scoped_df[
        (scoped_df["K值"] < K_THRESHOLD) & beat_or_bench
    ].sort_values(by=["年化報酬率"], ascending=False, na_position="last")

    heated_df = scoped_df[scoped_df["K值"] >= HEATED_K_THRESHOLD].sort_values(
        by=["K值"], ascending=False, na_position="last"
    )

    blocks: List[str] = [
        (
            f"📈 <b>ETF 動態清單 · {_esc(today_str)}</b>\n"
            f"總覽：候選 <code>{len(scoped_df)}</code> 檔"
            f" ｜ 🏆 布局 <code>{len(win_base_df)}</code>"
            f" ｜ 🔥 升溫 <code>{len(heated_df)}</code>"
        ),
        f"\n{DIVIDER}\n🏆 <b>布局價值（{len(win_base_df)} 檔）</b>",
    ]

    if len(win_base_df) > 0:
        for sym, row in win_base_df.iterrows():
            blocks.append(_format_item_lines_value(str(sym), row))
    else:
        blocks.append("<i>（今日無符合條件標的）</i>")

    # Always render heated heading even when 0 items match
    blocks.append(f"\n{DIVIDER}\n🔥 <b>位階升溫（{len(heated_df)} 檔）</b>")
    if len(heated_df) > 0:
        for sym, row in heated_df.iterrows():
            blocks.append(_format_item_lines_heated(str(sym), row))
    else:
        blocks.append("<i>（今日無 K ≥ 85 過熱標的）</i>")

    if insert_df is not None and len(insert_df) > 0:
        items = [
            f"<code>{_esc(strip_ticker_suffix(sym))}</code> {_esc(row.get('ticker', ''))}"
            for sym, row in insert_df.iterrows()
        ]
        blocks.append(f"\n{DIVIDER}\n✨ <b>今日新增（{len(insert_df)}）</b>")
        blocks.extend(items)

    if remove_df is not None and len(remove_df) > 0:
        items = [
            f"<code>{_esc(strip_ticker_suffix(sym))}</code> {_esc(row.get('ticker', ''))}"
            for sym, row in remove_df.iterrows()
        ]
        blocks.append(f"\n{DIVIDER}\n🔻 <b>今日移除（{len(remove_df)}）</b>")
        blocks.extend(items)

    return _chunk_blocks(blocks, max_len=max_len)


def build_dashboard_keyboard(
    dashboard_url: str = DEFAULT_DASHBOARD_URL,
) -> Dict[str, Any]:
    """Build Inline Keyboard linking directly to the GitHub Pages dashboard."""
    base = dashboard_url.rstrip("/") + "/"
    return {
        "inline_keyboard": [
            [
                {"text": "📊 開啟完整儀表板", "url": base},
                {"text": "🏆 直達布局價值", "url": f"{base}#value"},
            ]
        ]
    }


def build_failure_alert_message(
    today_str: str,
    stage: str,
    reason: str,
) -> str:
    """Build failure alert message reminding the user to manually re-run the workflow."""
    safe_date = _esc(today_str)
    safe_stage = _esc(stage)
    safe_reason = _esc(reason)[:600]
    return (
        f"⚠️ <b>ETF 排程異常提醒 · {safe_date}</b>\n\n"
        f"{DIVIDER}\n"
        f"• 異常階段：<b>{safe_stage}</b>\n"
        f"• 原因摘要：<code>{safe_reason}</code>\n\n"
        "🛡 為避免覆寫歷史紀錄，<b>今日未更新</b> <code>ETF動態清單.xlsx</code> 與網頁資料。\n"
        "🔁 請點擊下方按鈕前往 GitHub Actions <b>手動重新執行排程</b>。"
    )


def build_failure_keyboard(
    actions_url: str = DEFAULT_ACTIONS_URL,
) -> Dict[str, Any]:
    """Build Inline Keyboard linking to the GitHub Actions workflow page."""
    return {
        "inline_keyboard": [
            [
                {"text": "🔁 前往 GitHub Actions 手動重跑", "url": actions_url},
            ]
        ]
    }


def send_telegram_message(
    bot_token: Optional[str],
    chat_id: Optional[str],
    message_text: str,
    *,
    parse_mode: str = "HTML",
    reply_markup: Optional[Dict[str, Any]] = None,
    session: Optional[requests.Session] = None,
    max_retries: int = 3,
    timeout: int = 15,
) -> Dict[str, Any]:
    """Send one Telegram message with JSON response parsing and retry/backoff."""
    if not bot_token or not chat_id:
        print("❌ Telegram 設定缺失：TG_BOT_TOKEN 或 TG_CHAT_ID 未設定")
        return {"ok": False, "error_code": None, "description": "Missing credentials"}

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": message_text,
        "parse_mode": parse_mode,
        "link_preview_options": {"is_disabled": True},
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    requester = session or requests
    last_error: Dict[str, Any] = {"ok": False, "error_code": None, "description": "Unknown error"}

    for attempt in range(max_retries):
        try:
            resp = requester.post(url, json=payload, timeout=timeout)
            try:
                data = resp.json()
            except ValueError:
                data = {}

            if resp.status_code == 200 and data.get("ok") is True:
                msg_id = (data.get("result") or {}).get("message_id")
                print(f"✅ Telegram 訊息推播成功！（message_id={msg_id}）")
                return data

            error_code = data.get("error_code", resp.status_code)
            description = data.get("description") or resp.text[:300]
            retry_after = (data.get("parameters") or {}).get("retry_after")
            last_error = {
                "ok": False,
                "error_code": error_code,
                "description": description,
            }

            if error_code == 429 and attempt < max_retries - 1:
                delay = min(float(retry_after or 2**attempt), 30.0)
                print(f"⚠️ Telegram 觸發限流 (429)，{delay:.1f}s 後重試...")
                time.sleep(delay)
                continue
            if resp.status_code >= 500 and attempt < max_retries - 1:
                delay = float(2**attempt)
                print(f"⚠️ Telegram 伺服器暫時異常 ({resp.status_code})，{delay:.1f}s 後重試...")
                time.sleep(delay)
                continue

            print(f"❌ Telegram 發送失敗（{error_code}）：{description}")
            return last_error
        except requests.RequestException as exc:
            last_error = {
                "ok": False,
                "error_code": None,
                "description": str(exc),
            }
            if attempt < max_retries - 1:
                delay = float(2**attempt)
                print(f"⚠️ Telegram 連線異常（第 {attempt + 1} 次）：{exc}，{delay:.1f}s 後重試...")
                time.sleep(delay)
            else:
                print(f"❌ Telegram 連線異常: {exc}")

    return last_error


def send_telegram_chunks(
    bot_token: Optional[str],
    chat_id: Optional[str],
    messages: List[str],
    *,
    reply_markup: Optional[Dict[str, Any]] = None,
    session: Optional[requests.Session] = None,
) -> bool:
    """Send multiple message chunks sequentially, attaching reply_markup to the last chunk."""
    if not messages:
        return False
    all_ok = True
    total = len(messages)
    for idx, msg in enumerate(messages):
        markup = reply_markup if idx == total - 1 else None
        res = send_telegram_message(
            bot_token,
            chat_id,
            msg,
            reply_markup=markup,
            session=session,
        )
        if not res.get("ok"):
            all_ok = False
    return all_ok
