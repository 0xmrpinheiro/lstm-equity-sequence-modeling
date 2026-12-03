import json
import os
import subprocess
import sys
import tempfile
import textwrap
from datetime import date
from pathlib import Path
from unittest import TestCase, mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from Models.neural_network_forecaster import prepare_holdout
from sequence_modeling import (
    LOOKBACK,
    TICKER_RE,
    PriceDataError,
    clean_history,
    download_history,
    read_price_csv,
    sample_prices,
    windows_for_targets,
)
from yahoo_prices import classify


ROOT = Path(__file__).resolve().parents[1]


class SequenceTests(TestCase):
    def test_window_ends_before_target(self):
        features, labels = windows_for_targets(np.arange(9), [3, 7], lookback=3)
        np.testing.assert_array_equal(features[:, :, 0], [[0, 1, 2], [4, 5, 6]])
        np.testing.assert_array_equal(labels, [3, 7])

    def test_holdout_scaler_ignores_validation_and_test_extremes(self):
        close = sample_prices()["Close"].copy()
        cutoff = int(len(close) * 0.70)
        close.iloc[cutoff:] = 1000
        scaler, train_end, val_end, train, validation, test_indices, test = prepare_holdout(close)
        self.assertEqual(scaler.data_max_[0], close.iloc[:cutoff].max())
        self.assertEqual(train[0].shape, (train_end - LOOKBACK, LOOKBACK, 1))
        self.assertEqual(len(validation[1]), val_end - train_end)
        self.assertEqual(test_indices[0], val_end)
        self.assertEqual(len(test[1]), len(close) - val_end)

    def test_clean_history_selects_exact_ticker_and_sorts_dates(self):
        prices = pd.DataFrame(
            [[11, 20], [10, 19]], index=pd.to_datetime(["2024-01-03", "2024-01-02"]),
            columns=pd.MultiIndex.from_tuples([("Close", "MSFT"), ("Close", "AAPL")]),
        )
        self.assertEqual(clean_history(prices, "MSFT")["Close"].tolist(), [10, 11])
        with self.assertRaises(ValueError):
            clean_history(prices, "SPY")
        self.assertIsNotNone(TICKER_RE.fullmatch("BRK-B"))
        self.assertIsNone(TICKER_RE.fullmatch("NOT A TICKER"))


class DownloadTests(TestCase):
    """No test here uses the network; yfinance is replaced by a local stand-in."""

    def run_download(self, yfinance_source, code):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "yfinance.py").write_text(textwrap.dedent(yfinance_source), encoding="utf-8")
            paths = os.pathsep.join([folder, str(ROOT)])
            return subprocess.run(
                [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=180,
                env={**os.environ, "PYTHONPATH": paths, "TF_CPP_MIN_LOG_LEVEL": "3"}, check=False,
            )

    def test_download_works_after_the_model_was_loaded(self):
        # The stand-in uses the real curl_cffi, which breaks if it shares a
        # process with TensorFlow's libcurl. "download" serves the old code.
        result = self.run_download(
            """
            import sys
            import threading
            from http.server import HTTPServer, SimpleHTTPRequestHandler
            import pandas as pd
            from curl_cffi import requests

            def prices(*args, **kwargs):
                server = HTTPServer(("127.0.0.1", 0), SimpleHTTPRequestHandler)
                threading.Thread(target=server.handle_request, daemon=True).start()
                requests.get(f"http://127.0.0.1:{server.server_port}/", impersonate="chrome", timeout=20)
                assert "tensorflow" not in sys.modules, "shares a process with TensorFlow"
                dates = pd.DatetimeIndex(["2024-03-08", "2024-03-11"], tz="America/New_York", name="Date")
                return pd.DataFrame({"Close": [1.25, 2.5]}, index=dates)

            download = prices

            class Ticker:
                def __init__(self, ticker):
                    self.history = prices
            """,
            """
            import datetime
            from sequence_modeling import download_history, load_model
            load_model()
            frame = download_history("MSFT", datetime.date(2024, 3, 1), datetime.date(2024, 4, 1))
            print([str(day.date()) for day in frame.index], frame["Close"].tolist())
            """,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "['2024-03-08', '2024-03-11'] [1.25, 2.5]")

    def test_failures_are_named_and_only_network_failures_mention_the_network(self):
        class YFRateLimitError(Exception):
            pass

        class YFTzMissingError(Exception):
            pass

        class ImpersonateError(OSError):
            pass

        self.assertEqual(classify(YFRateLimitError()), "rate_limit")
        self.assertEqual(classify(YFTzMissingError()), "no_data")
        self.assertEqual(classify(OSError("HTTP Error 404: ")), "no_data")
        self.assertEqual(classify(OSError("HTTP Error 429: ")), "rate_limit")
        self.assertEqual(classify(ImpersonateError()), "other")
        self.assertEqual(classify(ConnectionResetError()), "network")
        chained = YFTzMissingError()
        chained.__context__ = TimeoutError()
        self.assertEqual(classify(chained), "network")

        for kind in ("no_data", "rate_limit", "network", "other"):
            reply = mock.Mock(returncode=1, stderr="", stdout=json.dumps({"kind": kind, "detail": "ImpersonateError: x"}))
            with mock.patch("sequence_modeling.subprocess.run", return_value=reply):
                with self.assertRaises(PriceDataError) as caught:
                    download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))
            self.assertEqual(caught.exception.kind, kind)
            self.assertEqual("network" in str(caught.exception), kind == "network")

    def test_a_crashed_download_process_reports_its_last_line(self):
        reply = mock.Mock(returncode=1, stdout="", stderr="Traceback\nModuleNotFoundError: No module named 'x'\n")
        with mock.patch("sequence_modeling.subprocess.run", return_value=reply):
            with self.assertRaisesRegex(PriceDataError, "library failed: ModuleNotFoundError"):
                download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))


class CsvTests(TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.csv"
            path.write_text(text, encoding="utf-8")
            return read_price_csv(path)

    def test_yfinance_history_file_with_mixed_utc_offsets(self):
        frame = self.load(
            "Date,Open,Close\n2024-03-08 00:00:00-05:00,1,10.5\n2024-03-11 00:00:00-04:00,1,11.5\n"
        )
        self.assertEqual([str(day.date()) for day in frame.index], ["2024-03-08", "2024-03-11"])
        self.assertEqual(frame["Close"].tolist(), [10.5, 11.5])

    def test_dates_east_of_utc_keep_their_local_day(self):
        frame = self.load("Date,Close\n2024-01-04 00:00:00+09:00,1\n2024-01-05 00:00:00+09:00,2\n")
        self.assertEqual([str(day.date()) for day in frame.index], ["2024-01-04", "2024-01-05"])

    def test_yfinance_download_file_with_three_header_rows(self):
        flat = self.load("Price,Close,Volume\nTicker,MSFT,MSFT\nDate,,\n2024-01-02,10,5\n2024-01-03,11,6\n")
        self.assertEqual(flat["Close"].tolist(), [10, 11])
        grouped = self.load("Ticker,MSFT,MSFT\nPrice,Close,Volume\nDate,,\n2024-01-02,10,5\n")
        self.assertEqual(grouped["Close"].tolist(), [10])

    def test_unusable_files_get_a_clear_error(self):
        cases = {
            "": "is empty",
            "Price,Close,Close\nTicker,AAPL,MSFT\nDate,,\n2024-01-02,1,2\n": "several tickers",
            "Open,Close\n1,2\n": "no Date column",
            "Date,Open\n2024-01-02,2\n": "no Close column",
            "Date,Close\n2024-01-02,2\nTotal,2\n": "unreadable date",
        }
        for text, message in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(text)


class AppSmokeTests(TestCase):
    def test_offline_sample_loads_bundled_model_and_renders_both_charts(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=45)
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(app.error, [item.value for item in app.error])
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertTrue(any(item.value == "Historical model replay" for item in app.subheader))

    def test_yahoo_errors_are_shown_as_they_are(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=45)
        app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=45)
        app.text_input[0].set_value("OTHER")
        failure = PriceDataError("other", "The download library failed: ImpersonateError.")
        with mock.patch("sequence_modeling.download_history", side_effect=failure):
            app.button[0].click().run(timeout=45)
        self.assertEqual(len(app.error), 1)
        self.assertIn("ImpersonateError", app.error[0].value)
        self.assertNotIn("network", app.error[0].value)

    def test_unexpected_errors_do_not_blame_the_network(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=45)
        app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=45)
        app.text_input[0].set_value("CRASH")
        with mock.patch("sequence_modeling.download_history", side_effect=RuntimeError("x")):
            app.button[0].click().run(timeout=45)
        self.assertIn("RuntimeError", app.error[0].value)
        self.assertNotIn("network", app.error[0].value)
