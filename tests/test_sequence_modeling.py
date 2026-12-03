import contextlib
import hashlib
import io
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

from Models.neural_network_forecaster import benchmark, main, prepare_holdout, verdict
from sequence_modeling import (
    LOOKBACK,
    MODEL_PATH,
    TICKER_RE,
    PriceDataError,
    clean_history,
    download_history,
    load_model,
    predict_prices,
    price_errors,
    read_price_csv,
    return_windows,
    sample_prices,
    windows_for_targets,
)
from yahoo_prices import classify


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_main(*args):
    printed = io.StringIO()
    with mock.patch("sys.argv", ["benchmark", *args]), contextlib.redirect_stdout(printed):
        main()
    return printed.getvalue()


class SequenceTests(TestCase):
    def test_window_ends_before_target(self):
        features, labels = windows_for_targets(np.arange(9), [3, 7], lookback=3)
        np.testing.assert_array_equal(features[:, :, 0], [[0, 1, 2], [4, 5, 6]])
        np.testing.assert_array_equal(labels, [3, 7])

    def test_return_window_uses_only_closes_before_its_target(self):
        close = np.exp(np.cumsum(np.arange(12, dtype=float)))  # Return k is k + 1.
        inputs, labels = return_windows(close, [4, 11], mean=0, std=1, lookback=3)
        np.testing.assert_allclose(inputs[:, :, 0], [[1, 2, 3], [8, 9, 10]], rtol=1e-6)
        np.testing.assert_allclose(labels, [4, 11], rtol=1e-6)
        for target in (4, 7, 11):
            changed = close.copy()
            changed[target:] *= 7
            before, _ = return_windows(close, [target], 0, 1, lookback=3)
            after, _ = return_windows(changed, [target], 0, 1, lookback=3)
            np.testing.assert_array_equal(before, after)

    def test_later_prices_never_change_the_standardizer_or_the_training_set(self):
        close = sample_prices()["Close"]
        original = prepare_holdout(close)
        rng = np.random.default_rng(0)
        # First change everything after training, then only the holdout.
        for cutoff in (original.train_end, original.validation_end):
            changed = close.copy()
            changed.iloc[cutoff:] = 1000 * np.exp(rng.normal(0, 0.5, len(close) - cutoff))
            other = prepare_holdout(changed)
            self.assertEqual((other.mean, other.std), (original.mean, original.std))
            for before, after in zip(original.train, other.train, strict=True):
                np.testing.assert_array_equal(before, after)
            if cutoff == original.validation_end:
                for before, after in zip(original.validation, other.validation, strict=True):
                    np.testing.assert_array_equal(before, after)

        returns = np.diff(np.log(close.to_numpy()[:original.train_end]))
        self.assertAlmostEqual(original.mean, returns.mean(), places=14)
        self.assertAlmostEqual(original.std, returns.std(), places=14)

    def test_holdout_prices_never_change_the_trained_model(self):
        close = sample_prices()["Close"]
        first = benchmark(close, epochs=1)
        changed = close.copy()
        changed.iloc[first.holdout.validation_end:] *= np.linspace(2, 9, len(first.holdout.test_indices))
        second = benchmark(changed, epochs=1)
        # Early stopping picks the best epoch by this loss, so it must not see the holdout either.
        self.assertEqual(first.validation_loss, second.validation_loss)
        for before, after in zip(first.model.get_weights(), second.model.get_weights(), strict=True):
            np.testing.assert_array_equal(before, after)

    def test_holdout_shapes(self):
        close = sample_prices()["Close"]
        data = prepare_holdout(close)
        self.assertEqual(data.train[0].shape, (data.train_end - LOOKBACK - 1, LOOKBACK, 1))
        self.assertEqual(len(data.validation[1]), data.validation_end - data.train_end)
        self.assertEqual(data.test_indices[0], data.validation_end)
        self.assertEqual(len(data.test[1]), len(close) - data.validation_end)

    def test_a_trending_holdout_stays_inside_the_training_scale(self):
        steps = np.random.default_rng(1).normal(0.002, 0.01, 600)
        close = pd.Series(50 * np.exp(np.cumsum(steps)), index=pd.bdate_range("2020-01-01", periods=600))
        data = prepare_holdout(close)
        self.assertLess(abs(data.test[0].mean() - data.train[0].mean()), 0.5)
        self.assertTrue(0.5 < data.test[0].std() / data.train[0].std() < 2)

    def test_constant_prices_get_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "never change"):
            prepare_holdout(sample_prices()["Close"] * 0 + 5)

    def test_forecast_return_is_applied_to_the_previous_close(self):
        prices = predict_prices(lambda inputs, training: np.full((len(inputs), 1), 2.0), np.zeros((2, 3, 1)),
                                [100, 200], mean=0.01, std=0.02)
        np.testing.assert_allclose(prices, np.array([100, 200]) * np.exp(0.05))

    def test_price_errors(self):
        scores = price_errors([1, 2, 3, 4, 5], [1, 2, 3, 4, 10])
        self.assertAlmostEqual(scores["mae"], 1)
        self.assertAlmostEqual(scores["rmse"], 5 ** 0.5)

    def test_clean_history_selects_exact_ticker_and_sorts_dates(self):
        prices = pd.DataFrame(
            [[11, 20], [10, 19]], index=pd.to_datetime(["2024-01-03", "2024-01-02"]),
            columns=pd.MultiIndex.from_tuples([("Close", "MSFT"), ("Close", "AAPL")]),
        )
        self.assertEqual(clean_history(prices, "MSFT")["Close"].tolist(), [10, 11])
        with self.assertRaises(ValueError):
            clean_history(prices, "SPY")

    def test_ticker_pattern(self):
        for ticker in ("MSFT", "BRK-B", "^GSPC", "BTC-USD", "7203.T", "EURUSD=X", "M&M.NS"):
            self.assertIsNotNone(TICKER_RE.fullmatch(ticker), ticker)
        for ticker in ("", "AAPL,MSFT", "NOT A TICKER", "--help", "../x", "msft"):
            self.assertIsNone(TICKER_RE.fullmatch(ticker), ticker)


class BenchmarkTests(TestCase):
    def test_metrics_match_an_independent_calculation(self):
        close = sample_prices()["Close"]
        run = benchmark(close, epochs=1)
        values, start = close.to_numpy(), run.holdout.validation_end
        moves = np.abs(np.diff(values))[start - 1:]
        self.assertAlmostEqual(run.metrics["Previous close"]["mae"], moves.mean(), places=9)
        self.assertEqual(run.epochs_run, 1)
        self.assertLess(run.metrics["LSTM"]["mae"], 3 * moves.mean())

    def test_verdict_needs_every_seed_to_agree_by_the_margin(self):
        self.assertEqual(verdict([0.90, 0.95]), "LSTM better")
        self.assertEqual(verdict([1.03, 1.10]), "previous close better")
        self.assertEqual(verdict([0.90, 0.99]), "no clear difference")
        self.assertEqual(verdict([0.99, 1.01]), "no clear difference")

    def test_command_writes_metrics_and_a_csv_that_reloads_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            metrics, prices, model = (Path(folder) / name for name in ("m.json", "p.csv", "model.keras"))
            printed = run_main("--sample", "--epochs", "1", "--seed", "7", "--metrics-json", str(metrics),
                               "--save-csv", str(prices), "--output", str(model))
            self.assertIn("at least 5 seeds", printed)
            result = json.loads(metrics.read_text(encoding="utf-8"))
            record = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(record["model_sha256"], sha256(model))
            self.assertEqual(result["data"]["close_csv_sha256"], sha256(prices))
            pd.testing.assert_series_equal(
                read_price_csv(prices)["Close"], sample_prices()["Close"], check_freq=False, check_exact=True
            )
        self.assertEqual([run["seed"] for run in result["lstm_runs"]], [7])
        run = result["lstm_runs"][0]
        self.assertAlmostEqual(run["mae_ratio"], run["mae"] / result["baselines"]["Previous close"]["mae"])

    def test_existing_files_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            existing = Path(folder) / "kept.csv"
            existing.write_text("keep me", encoding="utf-8")
            for option in ("--save-csv", "--metrics-json"):
                with self.subTest(option), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                    run_main("--sample", option, str(existing))
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep me")


class PublishedResultTests(TestCase):
    def setUp(self):
        self.result = json.loads((ROOT / "docs/results/msft-2000-2024.json").read_text(encoding="utf-8"))
        self.record = json.loads(MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))

    def test_bundled_model_matches_its_record(self):
        self.assertEqual(self.record["model_file"], MODEL_PATH.name)
        self.assertEqual(self.record["model_sha256"], sha256(MODEL_PATH))
        self.assertEqual(load_model().input_shape, (None, LOOKBACK, 1))

    def test_readme_numbers_come_from_the_saved_results(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        base = self.result["baselines"]["Previous close"]["mae"]
        rows = [("Previous close", self.result["baselines"]["Previous close"]), ("Drift", self.result["baselines"]["Drift"])]
        rows += [(f"LSTM, seed {run['seed']}", run) for run in self.result["lstm_runs"]]
        self.assertEqual(len(rows), 7)
        for name, scores in rows:
            numbers = f"| ${scores['mae']:.3f} | ${scores['rmse']:.3f} | {scores['mae'] / base:.4f} |"
            self.assertTrue(any(line.startswith(f"| {name}") and line.endswith(numbers)
                                for line in readme.splitlines()), (name, numbers))
        summary = self.result["summary"]
        self.assertIn(f"between {summary['mae_ratio_min']:.4f} and {summary['mae_ratio_max']:.4f}", readme)
        self.assertEqual(summary["verdict"], "no clear difference")

    def test_model_card_numbers_come_from_the_record(self):
        card = (ROOT / "Models/MODEL_CARD.md").read_text(encoding="utf-8")
        run = self.record["lstm_runs"][0]
        self.assertIn(f"${run['mae']:.3f}", card)
        self.assertIn(f"${self.record['baselines']['Previous close']['mae']:.3f}", card)
        self.assertIn(f"ran {run['epochs_run']}", card)
        self.assertIn(self.record["split"]["training_ends"], card)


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
        self.assertEqual(len(app.table), 1)
        self.assertEqual(list(app.table[0].value.index), ["LSTM replay", "Previous close"])
        self.assertEqual(list(app.table[0].value.columns), ["MAE", "RMSE"])
        self.assertIn("Previous close", app.get("plotly_chart")[1].proto.spec)

    def test_dates_reach_2000_and_stop_at_today(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=45)
        app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=45)
        for picker in app.date_input:
            self.assertLessEqual(picker.min, date(2000, 1, 1))
            self.assertLessEqual(picker.max, date.today())

    def test_shortest_replay(self):
        for rows, charts in ((101, 1), (102, 2)):
            frame = sample_prices().iloc[:rows]
            with self.subTest(rows), mock.patch("sequence_modeling.sample_prices", return_value=frame):
                app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=45)
            self.assertFalse(app.exception or app.error)
            self.assertEqual(len(app.get("plotly_chart")), charts)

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
