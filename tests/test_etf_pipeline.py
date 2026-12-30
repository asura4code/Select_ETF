# -*- coding: utf-8 -*-
"""Unit and numerical-parity tests for Select_ETF modular pipeline."""

import importlib.util
import json
import math
import unittest
from unittest.mock import MagicMock, patch

from src import config

HAS_SCIENTIFIC = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "pandas", "requests")
)


class TestConfigHelpers(unittest.TestCase):
    def test_strip_ticker_suffix(self):
        self.assertEqual(config.strip_ticker_suffix("0050.TW"), "0050")
        self.assertEqual(config.strip_ticker_suffix("009823.TWO"), "009823")
        self.assertEqual(config.strip_ticker_suffix("00411A.TWO"), "00411A")
        self.assertEqual(config.strip_ticker_suffix("00631L"), "00631L")

    def test_market_from_symbol(self):
        self.assertEqual(config.market_from_symbol("0050.TW"), "TWSE")
        self.assertEqual(config.market_from_symbol("00989B.TWO"), "TPEx")

    def test_excel_columns_exact_count(self):
        self.assertEqual(len(config.EXCEL_COLUMNS), 25)
        self.assertIn("平均成交金額", config.EXCEL_COLUMNS)
        self.assertIn("成交金額", config.EXCEL_COLUMNS)
        self.assertEqual(config.EXCEL_COLUMNS[0], "ticker")
        self.assertEqual(config.EXCEL_COLUMNS[-1], "成交金額")

    def test_taipei_timezone_offset(self):
        now_tw = config.taipei_now()
        self.assertEqual(now_tw.utcoffset().total_seconds(), 8 * 3600)


@unittest.skipUnless(HAS_SCIENTIFIC, "numpy/pandas/requests not installed in this environment")
class TestPipelineWithScientificStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import pandas as pd
        import requests

        from src import fetcher, metrics, notifier

        cls.np = np
        cls.pd = pd
        cls.requests = requests
        cls.fetcher = fetcher
        cls.metrics = metrics
        cls.notifier = notifier

    def test_apply_split_adjustment_preserves_amount(self):
        df = self.pd.DataFrame(
            {
                "Open": [200.0, 50.0],
                "High": [204.0, 52.0],
                "Low": [196.0, 49.0],
                "Close": [200.0, 51.0],
                "Volume": [1000.0, 4000.0],
                "Amount": [200000.0, 204000.0],
                "Dividend": [4.0, 0.0],
            },
            index=["2025-06-17", "2025-06-18"],
        )
        out = self.fetcher.apply_split_adjustment(df, "0050.TW")
        # 1-for-4 split effective 2025-06-18
        self.assertAlmostEqual(out.loc["2025-06-17", "Close"], 50.0)
        self.assertAlmostEqual(out.loc["2025-06-17", "Volume"], 4000.0)
        self.assertAlmostEqual(out.loc["2025-06-17", "Dividend"], 1.0)
        # Amount MUST remain invariant
        self.assertAlmostEqual(out.loc["2025-06-17", "Amount"], 200000.0)
        self.assertAlmostEqual(out.loc["2025-06-18", "Close"], 51.0)

    def test_calc_bollinger_20_matches_np_std_ddof0(self):
        rng = self.np.random.default_rng(42)
        close = 50.0 + self.np.cumsum(rng.normal(0.05, 1.0, size=120))
        ma20, std20, lower = self.metrics.calc_bollinger_20(close, window=20)
        expected_std = self.np.full(len(close), self.np.nan)
        for i in range(19, len(close)):
            expected_std[i] = self.np.std(close[i - 19 : i + 1])
        self.np.testing.assert_allclose(std20, expected_std, rtol=1e-12, atol=1e-12, equal_nan=True)
        self.np.testing.assert_allclose(lower, ma20 - 2.0 * expected_std, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_calc_taiwan_kd_flat_price(self):
        arr = self.np.full(20, 10.0)
        k, d = self.metrics.calc_taiwan_kd(arr, arr, arr)
        self.assertTrue(self.np.isnan(k[7]))
        self.assertAlmostEqual(k[8], 50.0)
        self.assertAlmostEqual(k[-1], 50.0)
        self.assertAlmostEqual(d[-1], 50.0)

    def test_vectorized_backtest_matches_reference_nested_loop(self):
        rng = self.np.random.default_rng(7)
        n = 250
        close = 20.0 + self.np.cumsum(rng.normal(0.03, 0.4, size=n))
        close = self.np.maximum(close, 5.0)
        dividend = self.np.where(self.np.arange(n) % 45 == 10, 0.35, 0.0)
        buy = (rng.random(n) < 0.25).astype(int)
        sell = (rng.random(n) < 0.12).astype(int)

        # Reference nested loop matching original ETF_Model_雲端版.py logic
        records = []
        for i in range(n):
            if buy[i] == 1:
                future_sells = [j for j in range(i + 1, n) if sell[j] > 0]
                if not future_sells:
                    continue
                j = future_sells[0]
                sub_c = close[i : j + 1]
                sub_d = dividend[i : j + 1]
                sub_b = buy[i : j + 1]
                vols = (1.0 / sub_c) * sub_b
                vol_ttl = self.np.cumsum(vols)
                val_dvd = sub_d * vol_ttl
                buy_cnt = int(sub_b.sum())
                if buy_cnt > 0:
                    rt = (sub_c[-1] * vol_ttl[-1] + val_dvd.sum()) / buy_cnt - 1.0
                    records.append((rt, j - i + 1))

        got = self.metrics.run_overlapping_backtest(close, dividend, buy, sell)
        self.assertIsNotNone(got)
        rts = self.np.array([r[0] for r in records])
        durs = self.np.array([r[1] for r in records])
        self.assertEqual(got["進場次數"], len(records))
        self.assertEqual(got["總進場期間"], int(durs.sum()))
        self.assertAlmostEqual(got["勝率(%)"], round(float(self.np.sum(rts > 0)) / len(rts) * 100, 2), places=2)
        self.assertAlmostEqual(got["總報酬率(%)"], round(float(rts.sum()) * 100, 2), places=2)
        self.assertAlmostEqual(got["平均報酬率(%)"], round(float(rts.sum()) * 100 / len(rts), 2), places=2)
        self.assertAlmostEqual(got["最大報酬率(%)"], round(float(rts.max()) * 100, 2), places=2)
        self.assertAlmostEqual(got["最小報酬率(%)"], round(float(rts.min()) * 100, 2), places=2)

    def test_single_point_failure_raises_market_list_error(self):
        fake_session = MagicMock()
        with patch.object(self.fetcher, "fetch_twse_etf_list", return_value=[{"證券代號": "0050.TW", "證券名稱": "元大台灣50"}]), \
             patch.object(self.fetcher, "fetch_tpex_etf_list", side_effect=RuntimeError("TPEx timeout")):
            with self.assertRaises(self.fetcher.MarketListFetchError) as ctx:
                self.fetcher.fetch_all_etf_tickers(fake_session)
        self.assertEqual(ctx.exception.failed_sources, ["TPEx"])

    def test_notifier_template_b_and_escaping_and_chunking(self):
        df = self.pd.DataFrame(
            [
                {
                    "ticker": "貝萊德A級公司債",
                    "price": 15.10,
                    "K值": 20.11,
                    "評分": 2,
                    "報酬差": 0.1474,
                    "勝率(%)": 90.0,
                    "平均成交金額": 7058631.0,
                    "年化報酬率": 54.17,
                },
                {
                    "ticker": "群益S&P500",
                    "price": 10.40,
                    "K值": 85.23,
                    "評分": 2,
                    "報酬差": 0.1289,
                    "勝率(%)": 100.0,
                    "平均成交金額": 15590318.0,
                    "年化報酬率": math.nan,
                },
            ],
            index=["00991B.TW", "009823.TWO"],
        )
        msgs = self.notifier.build_daily_messages(df, None, None, "2026-12-26")
        self.assertEqual(len(msgs), 1)
        text = msgs[0]
        self.assertNotIn(".TW", text)
        self.assertNotIn(".TWO", text)
        self.assertIn("群益S&amp;P500", text)
        self.assertIn("00991B", text)
        self.assertIn("🏆 <b>布局價值（1 檔）</b>", text)
        self.assertIn("🔥 <b>位階升溫（1 檔）</b>", text)
        # NaN annualized return must format cleanly without raising
        self.assertIn("年化 <b>-</b>", text)

        # Heated=0 still keeps header
        msgs_no_heat = self.notifier.build_daily_messages(df.iloc[:1], None, None, "2026-12-26")
        self.assertIn("🔥 <b>位階升溫（0 檔）</b>", msgs_no_heat[0])

        # Test chunking under small max_len
        big_msgs = self.notifier.build_daily_messages(df, None, None, "2026-12-26", max_len=160)
        self.assertGreater(len(big_msgs), 1)
        self.assertTrue(all(len(m) <= 160 for m in big_msgs))

    def test_notifier_failure_alert_and_retry(self):
        alert = self.notifier.build_failure_alert_message(
            "2026-12-26", "抓取 TWSE/TPEx 清單", "TPEx timeout <504>"
        )
        self.assertIn("手動重新執行排程", alert)
        self.assertIn("&lt;504&gt;", alert)
        kb = self.notifier.build_failure_keyboard()
        self.assertIn("inline_keyboard", kb)

        resp_429 = MagicMock(status_code=429, text='{"ok":false}')
        resp_429.json.return_value = {"ok": False, "error_code": 429, "description": "Too Many Requests", "parameters": {"retry_after": 0}}
        resp_ok = MagicMock(status_code=200, text='{"ok":true}')
        resp_ok.json.return_value = {"ok": True, "result": {"message_id": 77}}

        sess = MagicMock()
        sess.post.side_effect = [resp_429, resp_ok]
        with patch("src.notifier.time.sleep"):
            res = self.notifier.send_telegram_message("tok", "123", "hi", session=sess)
        self.assertTrue(res.get("ok"))
        self.assertEqual(res["result"]["message_id"], 77)
        self.assertEqual(sess.post.call_count, 2)

        # Missing credentials short-circuit cleanly
        missing = self.notifier.send_telegram_message("", "123", "hi", session=sess)
        self.assertFalse(missing.get("ok"))

    def test_build_frontend_payload_strict_json_and_0050_rule(self):
        df = self.pd.DataFrame(
            [
                {
                    "ticker": "元大台灣50",
                    "price": 89.25,
                    "K值": 30.0,  # 0050.TW gets special 勝大盤 tag and qualifies for 布局 when K<50
                    "評分": 2,
                    "成立以來報酬": 1.0,
                    "同期大盤報酬": 1.0,
                    "報酬差": 0.0,
                    "累計配息": 20.0,
                    "平均成交金額": 6710519807.0,
                    "成交金額": 6710519807.0,
                    "進場次數": 500,
                    "勝率(%)": 90.0,
                    "平均報酬率(%)": 2.27,
                    "總報酬率(%)": 1135.0,
                    "年化報酬率": math.nan,
                    "最大報酬率(%)": 10.0,
                    "最小報酬率(%)": -5.0,
                    "報酬差(%)": 5.0,
                    "總進場期間": 5000,
                    "平均持有期間": 10.0,
                    "20dma": 88.0,
                    "Lower_band": 84.0,
                    "p_20dma": 1.014,
                    "p_Lower_band": 1.062,
                    "首次加入日期": "2026-12-26",
                },
            ],
            index=["0050.TW"],
        )
        payload = self.metrics.build_frontend_payload(
            df, None, None, updated_at_tw="2026-12-26 19:12", market_date="2026-12-26"
        )
        dumped = json.dumps(payload, allow_nan=False, ensure_ascii=False)
        self.assertIn("0050", dumped)
        self.assertTrue(payload["items"][0]["is_value"])
        self.assertTrue(payload["items"][0]["is_beat_market"])
        self.assertTrue(payload["items"][0]["is_benchmark"])
        self.assertEqual(payload["meta"]["schema_version"], 2)
        self.assertEqual(payload["meta"]["qualified_count"], 1)
        self.assertEqual(payload["meta"]["beat_market_count"], 1)
        self.assertEqual(payload["meta"]["value_count"], 1)
        self.assertIsNotNone(payload["meta"]["benchmark_0050"])
        self.assertIsNone(payload["items"][0]["annualized_return"])

        # When 0050.TW has K >= 50, it keeps 勝大盤 tag but is NOT in 布局 (is_value=False)
        df_high_k = df.copy()
        df_high_k.loc["0050.TW", "K值"] = 66.8
        payload_high_k = self.metrics.build_frontend_payload(
            df_high_k, None, None, updated_at_tw="2026-12-29 20:51", market_date="2026-12-29"
        )
        self.assertTrue(payload_high_k["items"][0]["is_beat_market"])
        self.assertFalse(payload_high_k["items"][0]["is_value"])
        self.assertEqual(payload_high_k["meta"]["value_count"], 0)

    def test_evaluate_etfs_full_market_and_split_adjusted_daily_change(self):
        dates = self.pd.date_range("2025-06-01", periods=40, freq="B").strftime("%Y-%m-%d").tolist()

        def make_df(closes, div_val=0.0):
            return self.pd.DataFrame(
                {
                    "Open": closes,
                    "High": [c * 1.01 for c in closes],
                    "Low": [c * 0.99 for c in closes],
                    "Close": closes,
                    "Volume": [10000.0] * len(closes),
                    "Amount": [c * 10000.0 for c in closes],
                    "Dividend": [div_val if i == 15 else 0.0 for i in range(len(closes))],
                },
                index=dates,
            )

        # 0050.TW: steady benchmark with a 1-for-4 split at 2025-06-18 (dates[12])
        base_raw = [100.0] * 12 + [25.0] * 28
        base_raw[-2] = 25.0
        base_raw[-1] = 25.5
        df_0050 = self.fetcher.apply_split_adjustment(make_df(base_raw), "0050.TW")

        # Strong winner: rallies first (positive DCA score), dips (K < 40 buy), then rallies (K > 70 sell, excess >= 10%)
        win_closes = (
            [10.0 + i * 0.5 for i in range(13)]
            + [16.0 - (i + 1) * 0.45 for i in range(8)]
            + [12.4 + (i + 1) * 0.6 for i in range(19)]
        )
        # Weak loser: steady decline (negative return, NOT beat market, 0 trades)
        lose_closes = [20.0 - i * 0.25 for i in range(40)]

        all_data = {
            "0050.TW": df_0050,
            "00999.TW": make_df(win_closes),
            "00888.TWO": make_df(lose_closes),
        }
        ticker_list = self.pd.DataFrame(
            [
                {"證券代號": "0050.TW", "證券名稱": "元大台灣50"},
                {"證券代號": "00999.TW", "證券名稱": "強勢測試ETF"},
                {"證券代號": "00888.TWO", "證券名稱": "弱勢測試ETF"},
            ]
        ).set_index("證券代號")

        res = self.metrics.evaluate_etfs(all_data, ticker_list)
        # All 3 valid ETFs must be retained
        self.assertEqual(set(res.index), {"0050.TW", "00999.TW", "00888.TWO"})
        self.assertTrue(bool(res.loc["0050.TW", "勝過大盤"]))
        self.assertTrue(bool(res.loc["00999.TW", "勝過大盤"]))
        self.assertFalse(bool(res.loc["00888.TWO", "勝過大盤"]))
        # Split-adjusted daily change for 0050: (25.5 - 25.0) / 25.0 * 100 = +2.0%
        self.assertAlmostEqual(float(res.loc["0050.TW", "單日漲跌"]), 0.5, places=4)
        self.assertAlmostEqual(float(res.loc["0050.TW", "單日漲幅(%)"]), 2.0, places=2)
        # Verify loser's negative daily change
        expected_lose_chg = (lose_closes[-1] - lose_closes[-2]) / lose_closes[-2] * 100.0
        self.assertAlmostEqual(float(res.loc["00888.TWO", "單日漲幅(%)"]), round(expected_lose_chg, 2), places=2)

    def test_merge_historical_state_only_tracks_beat_market(self):
        import tempfile
        from pathlib import Path

        prev_df = self.pd.DataFrame(
            [
                {"ticker": "元大台灣50", "成立以來報酬": 1.0, "評分": 2, "報酬差": 0.0, "K值": 45.0, "勝率(%)": 90.0, "平均報酬率(%)": 2.0, "首次加入日期": "2026-12-20"},
                {"ticker": "舊勝出ETF", "成立以來報酬": 0.5, "評分": 2, "報酬差": 0.2, "K值": 35.0, "勝率(%)": 85.0, "平均報酬率(%)": 3.0, "首次加入日期": "2026-12-21"},
                {"ticker": "掉出ETF", "成立以來報酬": 0.4, "評分": 2, "報酬差": 0.15, "K值": 60.0, "勝率(%)": 80.0, "平均報酬率(%)": 2.0, "首次加入日期": self.np.nan},
            ],
            index=["0050.TW", "00991.TW", "00992.TW"],
        )
        curr_df = self.pd.DataFrame(
            [
                {"ticker": "元大台灣50", "成立以來報酬": 1.0, "評分": 2, "報酬差": 0.0, "K值": 44.0, "勝率(%)": 90.0, "平均報酬率(%)": 2.0, "勝過大盤": True},
                {"ticker": "舊勝出ETF", "成立以來報酬": 0.5, "評分": 2, "報酬差": 0.2, "K值": 36.0, "勝率(%)": 85.0, "平均報酬率(%)": 3.0, "勝過大盤": True},
                {"ticker": "新勝出ETF", "成立以來報酬": 0.6, "評分": 2, "報酬差": 0.25, "K值": 30.0, "勝率(%)": 88.0, "平均報酬率(%)": 4.0, "勝過大盤": True},
                {"ticker": "非勝出低K", "成立以來報酬": -0.1, "評分": 0, "報酬差": -0.3, "K值": 20.0, "勝率(%)": 50.0, "平均報酬率(%)": 0.5, "勝過大盤": False},
            ],
            index=["0050.TW", "00991.TW", "00993.TW", "00888.TWO"],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            excel_path = str(Path(tmpdir) / "prev.xlsx")
            prev_df.to_excel(excel_path)
            out, _, insert_df, remove_df = self.metrics.merge_historical_state(
                curr_df, excel_path, "2026-12-29"
            )
            self.assertEqual(list(insert_df.index), ["00993.TW"])
            self.assertEqual(list(remove_df.index), ["00992.TW"])
            self.assertEqual(out.loc["0050.TW", "首次加入日期"], "2026-12-20")
            self.assertEqual(out.loc["00991.TW", "首次加入日期"], "2026-12-21")
            self.assertEqual(out.loc["00993.TW", "首次加入日期"], "2026-12-29")
            # Non-beat-market low-K ETF must NOT receive a 首次加入日期
            self.assertTrue(self.pd.isna(out.loc["00888.TWO", "首次加入日期"]))

    def test_export_outputs_option_a_excel_and_v2_json(self):
        import tempfile
        from pathlib import Path

        rows = []
        for idx, (sym, name, beat, k_val, chg) in enumerate([
            ("0050.TW", "元大台灣50", True, 66.8, 2.19),
            ("00991B.TW", "貝萊德A級公司債", True, 12.1, -0.25),
            ("00878.TW", "國泰永續高股息", False, 88.5, 0.55),
        ]):
            rows.append({
                "index": sym,
                "ticker": name,
                "成立以來報酬": 1.0 if idx < 2 else 0.1,
                "同期大盤報酬": 1.0 if idx == 0 else 0.5,
                "price": 50.0,
                "單日漲跌": chg * 0.5,
                "單日漲幅(%)": chg,
                "K值": k_val,
                "進場次數": 10,
                "勝率(%)": 90.0,
                "平均報酬率(%)": 2.0,
                "平均持有期間": 10.0,
                "平均成交金額": 10000000.0,
                "首次加入日期": "2026-12-29" if beat and k_val < 50 else self.np.nan,
                "評分": 2 if idx < 2 else 1,
                "最大報酬率(%)": 5.0,
                "最小報酬率(%)": -1.0,
                "報酬差(%)": 4.0,
                "年化報酬率": 20.0 if idx < 2 else 5.0,
                "報酬差": 0.0 if idx == 0 else (0.15 if beat else -0.4),
                "累計配息": 1.0,
                "總報酬率(%)": 20.0,
                "總進場期間": 100,
                "p_20dma": 1.01,
                "p_Lower_band": 1.05,
                "20dma": 49.5,
                "Lower_band": 47.6,
                "成交金額": 12000000.0,
                "勝過大盤": beat,
            })
        df = self.pd.DataFrame(rows).set_index("index")

        with tempfile.TemporaryDirectory() as tmpdir:
            excel_path = str(Path(tmpdir) / "out.xlsx")
            json_path = str(Path(tmpdir) / "out.json")
            self.metrics.export_outputs(
                df, excel_path, json_path,
                insert_df=None, remove_df=None,
                updated_at_tw="2026-12-29 20:51", market_date="2026-12-29",
            )
            # Option A: Excel holds ONLY beat-market + 0050.TW with exact 25 columns
            ex_df = self.pd.read_excel(excel_path, index_col=0)
            self.assertEqual(set(ex_df.index), {"0050.TW", "00991B.TW"})
            self.assertEqual(list(ex_df.columns), config.EXCEL_COLUMNS)

            # JSON holds ALL 3 ETFs with schema v2 & daily change fields
            payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
            self.assertEqual(payload["meta"]["schema_version"], 2)
            self.assertEqual(payload["meta"]["total_count"], 3)
            self.assertEqual(payload["meta"]["qualified_count"], 2)
            self.assertEqual(payload["meta"]["beat_market_count"], 2)
            self.assertEqual(payload["meta"]["value_count"], 1)
            self.assertEqual(payload["meta"]["heated_count"], 0)
            self.assertEqual(payload["meta"]["all_heated_count"], 1)
            codes = {it["code"]: it for it in payload["items"]}
            self.assertIn("00878.TW", codes)
            self.assertFalse(codes["00878.TW"]["is_beat_market"])
            self.assertAlmostEqual(codes["00878.TW"]["daily_change_pct"], 0.55)
            self.assertTrue(codes["0050.TW"]["is_beat_market"])
            self.assertFalse(codes["0050.TW"]["is_value"])
            self.assertTrue(codes["00991B.TW"]["is_beat_market"])
            self.assertTrue(codes["00991B.TW"]["is_value"])

    def test_notifier_defensively_excludes_non_beat_market(self):
        df = self.pd.DataFrame(
            [
                {
                    "ticker": "元大台灣50",
                    "price": 90.80,
                    "K值": 66.8,
                    "評分": 2,
                    "報酬差": 0.0,
                    "勝率(%)": 90.8,
                    "平均成交金額": 1.3e10,
                    "年化報酬率": 6.0,
                    "勝過大盤": True,
                },
                {
                    "ticker": "勝出低K標的",
                    "price": 15.10,
                    "K值": 20.1,
                    "評分": 2,
                    "報酬差": 0.15,
                    "勝率(%)": 90.0,
                    "平均成交金額": 7e6,
                    "年化報酬率": 54.0,
                    "勝過大盤": True,
                },
                {
                    "ticker": "非勝出過熱ETF",
                    "price": 25.00,
                    "K值": 92.0,
                    "評分": 1,
                    "報酬差": -0.2,
                    "勝率(%)": 70.0,
                    "平均成交金額": 5e7,
                    "年化報酬率": 10.0,
                    "勝過大盤": False,
                },
            ],
            index=["0050.TW", "00991B.TW", "00878.TW"],
        )
        msgs = self.notifier.build_daily_messages(df, None, None, "2026-12-29")
        text = "\n".join(msgs)
        self.assertIn("候選 <code>2</code> 檔", text)
        self.assertIn("🏆 <b>布局價值（1 檔）</b>", text)
        self.assertIn("00991B", text)
        self.assertNotIn("00878", text)
        self.assertIn("🔥 <b>位階升溫（0 檔）</b>", text)

        # When 0050.TW has K < 50, it is eligible and appears in 布局價值
        df_low_k = df.copy()
        df_low_k.loc["0050.TW", "K值"] = 35.0
        msgs_low_k = self.notifier.build_daily_messages(df_low_k, None, None, "2026-12-29")
        text_low_k = "\n".join(msgs_low_k)
        self.assertIn("🏆 <b>布局價值（2 檔）</b>", text_low_k)
        self.assertIn("0050", text_low_k)
        self.assertNotIn("00878", text_low_k)


if __name__ == "__main__":
    unittest.main()
