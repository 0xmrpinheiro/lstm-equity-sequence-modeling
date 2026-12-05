import base64
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import keras
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from streamlit.testing.v1 import AppTest

from Models.neural_network_forecaster import (
    BenchmarkRun,
    benchmark,
    code_commit,
    main,
    prepare_holdout,
    summarize,
    verdict,
)
from Models.export_web_demo import (
    MODEL_JSON,
    REFERENCE_DAYS,
    REFERENCE_JSON,
    SAMPLE_CSV,
    dump,
    export_model,
    export_sample,
    reference_replay,
)
from sequence_modeling import (
    LOOKBACK,
    MODEL_PATH,
    TICKER_RE,
    PriceDataError,
    clean_history,
    download_history,
    fit_standardizer,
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
BENCHMARK = "Models.neural_network_forecaster"
APP_SECONDS = 180


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_main(*args):
    printed = io.StringIO()
    with mock.patch("sys.argv", ["benchmark", *args]), contextlib.redirect_stdout(printed):
        main()
    return printed.getvalue()


def fake_run(close, epochs, seed, verbose=0, error=2.0):
    """A finished benchmark run without any training."""
    data = prepare_holdout(close)
    metrics = {"LSTM": {"mae": error, "rmse": error + 1}, "Previous close": {"mae": 2.0, "rmse": 4.0},
               "Drift": {"mae": 5.0, "rmse": 6.0}}
    model = SimpleNamespace(save=lambda path: Path(path).write_bytes(b"model"))
    return BenchmarkRun(model, seed, epochs, 0.5, data, {}, metrics)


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

    def test_constant_growth_gets_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "fixed rate"):
            prepare_holdout(pd.Series(100 * 1.001 ** np.arange(900)))
        fit_standardizer(np.random.default_rng(0).normal(0, 1e-5, 100), 100)  # A quiet market still works.
        for value in (np.inf, np.nan):
            with self.assertRaises(ValueError), np.errstate(invalid="ignore"):
                fit_standardizer(np.array([0.01, value, 0.02]), 3)
        with self.assertRaises(ValueError), np.errstate(over="ignore"):
            fit_standardizer(np.array([1e200, -1e200]), 2)

    def test_forecast_return_is_applied_to_the_previous_close(self):
        prices = predict_prices(lambda inputs, training: np.full((len(inputs), 1), 2.0), np.zeros((2, 3, 1)),
                                [100, 200], mean=0.01, std=0.02)
        np.testing.assert_allclose(prices, np.array([100, 200]) * np.exp(0.05))

    def test_every_row_of_a_long_input_is_predicted_in_order_without_dropout(self):
        modes = []

        def model(inputs, training=None):
            modes.append(training)
            return inputs[:, -1]

        rows = np.arange(300) / 1000
        prices = predict_prices(model, np.tile(rows[:, None, None], (1, 5, 1)), np.full(300, 2.0), mean=0, std=1)
        np.testing.assert_allclose(prices, 2 * np.exp(rows))
        self.assertEqual(set(modes), {False})

    def test_split_is_70_15_15(self):
        data = prepare_holdout(sample_prices()["Close"])
        self.assertEqual((data.train_end, data.validation_end), (294, 357))
        self.assertEqual([len(part[1]) for part in (data.train, data.validation, data.test)], [193, 63, 63])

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

    def test_the_last_row_of_a_repeated_date_wins(self):
        days = pd.bdate_range("2024-01-01", periods=60)
        for seed in range(20):
            order = np.random.default_rng(seed).permutation(60)
            frame = pd.DataFrame({"Close": [1.0] * 60 + [2.0]}, index=[*days[order], days[30]])
            result = clean_history(frame)["Close"]
            self.assertEqual((len(result), result.iloc[30], result.sum()), (60, 2, 61), seed)

    def test_unusable_downloaded_prices_are_dropped(self):
        frame = pd.DataFrame({"Close": [1, 0, -2, np.nan, np.inf, 3]}, index=pd.bdate_range("2024-01-01", periods=6))
        self.assertEqual(clean_history(frame)["Close"].tolist(), [1, 3])
        with self.assertRaisesRegex(ValueError, "No valid closing prices"):
            clean_history(frame.iloc[1:3])

    def test_downloaded_dates_keep_their_local_day(self):
        index = pd.DatetimeIndex(["2024-01-04", "2024-01-05"], tz="Asia/Tokyo")
        for dates in (index, index.strftime("%Y-%m-%d %H:%M:%S%z"), index.astype(str)):
            result = clean_history(pd.DataFrame({"Close": [1, 2]}, index=dates))
            self.assertEqual([str(day) for day in result.index], ["2024-01-04 00:00:00", "2024-01-05 00:00:00"])
        mixed = pd.Index(["2024-03-08 00:00:00-0500", "2024-03-11 00:00:00-0400"])
        result = clean_history(pd.DataFrame({"Close": [1, 2]}, index=mixed))
        self.assertEqual([str(day) for day in result.index], ["2024-03-08 00:00:00", "2024-03-11 00:00:00"])

    def test_ticker_pattern(self):
        for ticker in ("MSFT", "BRK-B", "^GSPC", "BTC-USD", "7203.T", "EURUSD=X", "M&M.NS"):
            self.assertIsNotNone(TICKER_RE.fullmatch(ticker), ticker)
        for ticker in ("", "AAPL,MSFT", "NOT A TICKER", "--help", "../x", "msft", "A" * 16):
            self.assertIsNone(TICKER_RE.fullmatch(ticker), ticker)


class BenchmarkTests(TestCase):
    def test_metrics_match_an_independent_calculation(self):
        close = sample_prices()["Close"]
        run = benchmark(close, epochs=1)
        values, start = close.to_numpy(), run.holdout.validation_end
        moves = np.abs(np.diff(values))[start - 1:]
        self.assertAlmostEqual(run.metrics["Previous close"]["mae"], moves.mean(), places=9)
        changes = np.diff(np.log(values[:run.holdout.train_end]))
        np.testing.assert_allclose(run.predictions["Drift"], values[start - 1:-1] * np.exp(changes.mean()))
        drift_errors = np.abs(values[start:] - run.predictions["Drift"])
        self.assertAlmostEqual(run.metrics["Drift"]["mae"], drift_errors.mean(), places=9)
        self.assertEqual(run.epochs_run, 1)
        self.assertLess(run.metrics["LSTM"]["mae"], 3 * moves.mean())

    def test_training_uses_the_seed_shuffles_and_stops_on_validation_loss(self):
        stopping, shuffle = keras.callbacks.EarlyStopping, tf.data.Dataset.shuffle
        with (
            mock.patch("keras.utils.set_random_seed", wraps=keras.utils.set_random_seed) as seeded,
            mock.patch("keras.callbacks.EarlyStopping", side_effect=stopping) as stopped,
            mock.patch.object(tf.data.Dataset, "shuffle", autospec=True, side_effect=shuffle) as shuffled,
        ):
            run = benchmark(sample_prices()["Close"], epochs=1, seed=7)
        seeded.assert_called_once_with(7)
        stopped.assert_called_once_with(monitor="val_loss", patience=5, restore_best_weights=True)
        shuffled.assert_called_once_with(mock.ANY, len(run.holdout.train[1]), seed=7)

    def test_verdict_needs_every_seed_to_agree_by_the_margin(self):
        self.assertEqual(verdict([0.90, 0.92, 0.93, 0.94, 0.95]), "LSTM better")
        self.assertEqual(verdict([1.03, 1.04, 1.05, 1.06, 1.10]), "previous close better")
        self.assertEqual(verdict([0.90, 0.91, 0.92, 0.93, 0.99]), "no clear difference")
        self.assertEqual(verdict([1.01, 1.04, 1.05, 1.06, 1.10]), "no clear difference")
        self.assertEqual(verdict([0.99, 0.99, 1.00, 1.01, 1.01]), "no clear difference")

    def test_verdict_needs_five_seeds(self):
        self.assertEqual(verdict([0.5] * 4), "not enough seeds")
        with tempfile.TemporaryDirectory() as folder, mock.patch(f"{BENCHMARK}.benchmark", fake_run):
            for count, expected in ((4, "not enough seeds"), (5, "no clear difference")):
                path = Path(folder) / f"{count}.json"
                printed = run_main("--sample", "--seed", *map(str, range(count)), "--metrics-json", str(path))
                self.assertIn(f"Result: {expected}.", printed)
                self.assertEqual("at least 5 seeds" in printed, count == 4)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["summary"]["verdict"], expected)

    def test_summary_reports_every_run_and_the_right_dates(self):
        close = sample_prices()["Close"]
        runs = [fake_run(close, 1, seed, error=error) for seed, error in ((1, 2.0), (2, 3.0), (3, 7.0))]
        result = summarize({}, close, runs, 1, [1, 2, 3], None)
        self.assertEqual([run["mae_ratio"] for run in result["lstm_runs"]], [1, 1.5, 3.5])
        self.assertEqual([run["rmse_ratio"] for run in result["lstm_runs"]], [0.75, 1, 2])
        summary = result["summary"]
        self.assertEqual([summary[f"mae_ratio_{name}"] for name in ("min", "median", "max")], [1, 1.5, 3.5])
        days = [f"{close.index[i]:%Y-%m-%d}" for i in (293, 356, 357, 419)]
        self.assertEqual(list(result["split"].values()), [*days, 63])
        self.assertEqual(result["settings"]["seeds"], [1, 2, 3])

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

    def assert_refused(self, message, *args):
        """The command must stop with this message and train nothing."""
        errors = io.StringIO()
        with mock.patch(f"{BENCHMARK}.benchmark") as training, contextlib.redirect_stderr(errors):
            with self.subTest(args), self.assertRaises(SystemExit) as caught:
                run_main(*args)
            training.assert_not_called()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn(message, errors.getvalue())

    def test_wrong_options_stop_before_training(self):
        self.assert_refused("--epochs must be at least 1", "--sample", "--epochs", "0")
        for seeds in (("1", "1"), ("-1",), ("4294967296",)):
            self.assert_refused("--seed needs different whole numbers", "--sample", "--seed", *seeds)
        self.assert_refused("give one --seed", "--sample", "--seed", "1", "2", "--output", "never.keras")
        self.assert_refused("must be a .keras file", "--sample", "--output", "never.h5")
        for text in ("", "now", "junk", "20240101", "99999-01-01", "2024-02-30"):
            self.assert_refused("is not a date such as", "--ticker", "MSFT", "--start", text)

    def test_bad_output_paths_stop_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            model, record, kept = folder / "m.keras", folder / "m.json", folder / "kept"
            for existing in (model, record):
                existing.write_bytes(b"keep me")
                self.assert_refused("must be a new file", "--sample", "--output", str(model))
                self.assertEqual(existing.read_bytes(), b"keep me")
                existing.unlink()
            same = str(folder / "same")
            self.assert_refused("used twice", "--sample", "--metrics-json", same, "--save-csv", same)
            for option in ("--metrics-json", "--save-csv"):
                for path in (model, record, folder / "x" / ".." / "m.json"):
                    self.assert_refused("used twice", "--sample", "--output", str(model), option, str(path))
            kept.write_bytes(b"keep me")
            for option, name in (("--metrics-json", "x.json"), ("--save-csv", "x.csv"), ("--output", "x.keras")):
                self.assert_refused(option, "--sample", option, str(kept / name))
            self.assertEqual([path.name for path in folder.iterdir() if path.is_file()], ["kept"])

    def test_a_dangling_symlink_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            link, target = Path(folder) / "link.json", Path(folder) / "target"
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("This system does not allow symlinks.")
            self.assert_refused("must be a new file", "--sample", "--metrics-json", str(link))
            self.assertTrue(link.is_symlink() and not target.exists())

    def test_a_file_that_appears_during_training_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            for option, name in (("--metrics-json", "s.json"), ("--output", "m.keras")):
                path = Path(folder) / name

                def train(*args, **kwargs):
                    path.write_bytes(b"keep me")
                    return fake_run(*args, **kwargs)

                with self.subTest(option), mock.patch(f"{BENCHMARK}.benchmark", train), mock.patch("sys.stderr"):
                    with self.assertRaises(SystemExit):
                        run_main("--sample", option, str(path))
                self.assertEqual(path.read_bytes(), b"keep me")

    def test_model_is_saved_before_the_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "m.keras"
            with (
                mock.patch(f"{BENCHMARK}.benchmark", fake_run), mock.patch("sys.stderr"),
                mock.patch(f"{BENCHMARK}.save_scores", side_effect=OSError("disk full")),
                self.assertRaises(SystemExit),
            ):
                run_main("--sample", "--output", str(model), "--metrics-json", str(Path(folder) / "s.json"))
            self.assertEqual(model.read_bytes(), b"model")
            record = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual((record["model_file"], record["model_sha256"]), ("m.keras", sha256(model)))

    def test_a_stopped_run_keeps_the_finished_seeds(self):
        def train(close, epochs, seed, verbose):
            if seed == 3:
                raise KeyboardInterrupt
            return fake_run(close, epochs, seed)

        with tempfile.TemporaryDirectory() as folder:
            path, printed = Path(folder) / "s.json", io.StringIO()
            command = ["x", "--sample", "--seed", "1", "2", "3", "--metrics-json", str(path)]
            with (
                mock.patch(f"{BENCHMARK}.benchmark", train), mock.patch("sys.stderr"), mock.patch("sys.argv", command),
                contextlib.redirect_stdout(printed), self.assertRaises(SystemExit) as caught,
            ):
                main()
            result = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(caught.exception.code, 130)
        self.assertEqual([run["seed"] for run in result["lstm_runs"]], [1, 2])
        self.assertIn("LSTM (seed 2)", printed.getvalue())

    def test_scores_are_on_disk_after_each_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            path, finished = Path(folder) / "s.json", []

            def train(close, epochs, seed, verbose):
                if path.exists():
                    finished.append([run["seed"] for run in json.loads(path.read_bytes())["lstm_runs"]])
                return fake_run(close, epochs, seed)

            with mock.patch(f"{BENCHMARK}.benchmark", train):
                run_main("--sample", "--seed", "1", "2", "3", "--metrics-json", str(path))
        self.assertEqual(finished, [[1], [1, 2]])

    def test_code_commit_ignores_an_outer_repository_and_marks_changes(self):
        def git(folder, *args):
            subprocess.run(["git", "-C", str(folder), "-c", "user.email=a@example.com", "-c", "user.name=a", *args],
                           check=True, capture_output=True)

        with tempfile.TemporaryDirectory() as folder:
            outer = Path(folder).resolve()
            inner = outer / "copy"
            inner.mkdir()
            (outer / "file").write_text("1", encoding="utf-8")
            git(outer, "init")
            git(outer, "add", "file")
            git(outer, "commit", "-m", "x")
            with mock.patch(f"{BENCHMARK}.ROOT", inner):
                self.assertIsNone(code_commit())
            with mock.patch(f"{BENCHMARK}.ROOT", outer):
                self.assertRegex(code_commit(), "^[0-9a-f]{40}$")
                (outer / "file").write_text("22", encoding="utf-8")
                self.assertRegex(code_commit(), "^[0-9a-f]{40}-modified$")

    def test_code_commit_is_read_before_training(self):
        order = []

        def train(*args, **kwargs):
            order.append("training")
            return fake_run(*args, **kwargs)

        with mock.patch(f"{BENCHMARK}.benchmark", train):
            with mock.patch(f"{BENCHMARK}.code_commit", side_effect=lambda: order.append("commit")):
                run_main("--sample")
        self.assertEqual(order, ["commit", "training"])

    def test_files_the_readme_creates_are_ignored_by_git(self):
        lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertTrue({"/prices.csv", "/results.json"} <= set(lines))


class PublishedResultTests(TestCase):
    def setUp(self):
        self.result = json.loads((ROOT / "docs/results/msft-2000-2024.json").read_text(encoding="utf-8"))
        self.record = json.loads(MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))

    def test_bundled_model_matches_its_record(self):
        self.assertEqual(self.record["model_file"], MODEL_PATH.name)
        self.assertEqual(self.record["model_sha256"], sha256(MODEL_PATH))
        model = load_model()
        self.assertEqual(model.input_shape, (None, LOOKBACK, 1))
        weights = b"".join(part.tobytes() for part in model.get_weights())
        self.assertEqual(hashlib.sha256(weights).hexdigest(), self.record["weights_sha256"])

    def test_bundled_model_was_saved_by_the_oldest_allowed_keras(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        oldest = next(line for line in requirements if line.startswith("keras>=")).split(">=")[1].split(",")[0]
        with zipfile.ZipFile(MODEL_PATH) as file:
            saved_by = json.loads(file.read("metadata.json"))["keras_version"]
        self.assertTrue(saved_by.startswith(oldest + "."), (saved_by, oldest))
        self.assertEqual(self.record["resaved"]["keras"], saved_by)

    def test_an_unreadable_model_gets_a_clear_error(self):
        with mock.patch("keras.models.load_model", side_effect=TypeError("input_axes")):
            with self.assertRaisesRegex(ValueError, "installed Keras cannot read"):
                load_model()

    def test_a_model_that_holds_code_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "code.keras"
            keras.Sequential([keras.Input((3,)), keras.layers.Lambda(lambda x: x * 2)]).save(path)
            with self.assertRaisesRegex(ValueError, "(?i)lambda"):
                load_model(path)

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
        first, second = RuntimeError("a"), RuntimeError("b")
        first.__cause__, second.__cause__ = second, first
        self.assertEqual(classify(first), "other")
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

    def download(self, history, ticker="MSFT"):
        """Run the real download process with a stand-in yfinance.history."""
        source = """
            import atexit, json, os, sys
            from types import SimpleNamespace
            import pandas as pd
            config = SimpleNamespace(debug=SimpleNamespace(hide_exceptions=True))
            PRICES = pd.DataFrame({"Close": [1.5, 2.5]}, index=pd.DatetimeIndex(
                ["2024-01-02", "2024-01-03"], tz="America/New_York", name="Date"))
            class Ticker:
                def __init__(self, ticker):
                    self.ticker = ticker
                def history(self, **options):
                    HISTORY
            """
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "yfinance.py").write_text(
                textwrap.dedent(source).replace("HISTORY", history), encoding="utf-8")
            with mock.patch.dict(os.environ, PYTHONPATH=folder):
                return download_history(ticker, date(2024, 1, 1), date(2024, 2, 1))

    def test_yfinance_is_asked_for_adjusted_daily_prices_between_the_dates(self):
        with self.assertRaises(PriceDataError) as caught:
            self.download("raise RuntimeError(json.dumps([self.ticker, config.debug.hide_exceptions, options]))", "^GSPC")
        sent = json.loads(str(caught.exception).split("RuntimeError: ")[1])
        self.assertEqual(sent, ["^GSPC", False, {
            "start": "2024-01-01", "end": "2024-02-01", "interval": "1d", "auto_adjust": True, "raise_errors": True,
        }])

    def test_library_messages_never_reach_the_prices(self):
        for noise in ("print('noise')", "os.write(1, b'raw noise\\n')", "atexit.register(os.write, 1, b'late noise\\n')"):
            with self.subTest(noise):
                frame = self.download(f"{noise}; return PRICES")
                self.assertEqual(frame["Close"].tolist(), [1.5, 2.5])

    def test_an_empty_answer_is_named(self):
        with self.assertRaises(PriceDataError) as caught:
            self.download("return PRICES.iloc[:0]")
        self.assertEqual(caught.exception.kind, "no_data")

    def test_strange_answers_get_a_clear_error(self):
        for text in ("5", "[]", "{}", "null", '"x"', "", "\x00\xff"):
            for code in (0, 1):
                reply = mock.Mock(returncode=code, stderr="", stdout=text)
                with self.subTest(text, code=code), mock.patch("sequence_modeling.subprocess.run", return_value=reply):
                    with self.assertRaises(PriceDataError) as caught:
                        download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))
                    self.assertEqual(caught.exception.kind, "other")

    def test_the_download_process_gets_the_right_request_and_a_time_limit(self):
        prices = np.random.default_rng(0).uniform(1, 1000, 200)
        days = pd.bdate_range("2023-01-02", periods=200, name="Date")
        reply = mock.Mock(returncode=0, stderr="", stdout=pd.DataFrame({"Close": prices}, index=days).to_csv())
        with mock.patch("sequence_modeling.subprocess.run", return_value=reply) as run:
            frame = download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))
        np.testing.assert_array_equal(frame["Close"], prices)
        command, options = run.call_args.args[0], run.call_args.kwargs
        self.assertEqual(command, [sys.executable, str(ROOT / "yahoo_prices.py"), "MSFT", "2024-01-01", "2024-02-01"])
        self.assertEqual(options["timeout"], 120)
        with mock.patch("sequence_modeling.subprocess.run", side_effect=subprocess.TimeoutExpired("x", 120)):
            with self.assertRaises(PriceDataError) as caught:
                download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))
        self.assertEqual(caught.exception.kind, "timeout")

    def test_wrong_requests_never_start_a_download(self):
        first, second = date(2024, 1, 1), date(2024, 2, 1)
        with mock.patch("sequence_modeling.subprocess.run") as run:
            for request in (("NOT A TICKER", first, second), ("MSFT", first, first), ("MSFT", second, first)):
                with self.assertRaises(PriceDataError) as caught:
                    download_history(*request)
                self.assertEqual(caught.exception.kind, "input")
        run.assert_not_called()

    def test_a_crashed_download_process_reports_its_last_line(self):
        reply = mock.Mock(returncode=1, stdout="", stderr="Traceback\nModuleNotFoundError: No module named 'x'\n")
        with mock.patch("sequence_modeling.subprocess.run", return_value=reply):
            with self.assertRaisesRegex(PriceDataError, "library failed: ModuleNotFoundError"):
                download_history("MSFT", date(2024, 1, 1), date(2024, 2, 1))


class CsvTests(TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.csv"
            path.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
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
            "Date,Close\nnow,2\n": "YYYY-MM-DD",
            "Date,Close\n01/02/2024,2\n": "YYYY-MM-DD",
            "Date,Close\n2024-02-30,2\n": "unreadable date",
            "Date,Close\n9999-12-31,2\n": "unreadable date",
            "Date,Close\n2024-01-02,abc\n,2\n2024-01-04,3\n": r"2 bad row.*line 2 has an unusable price: 'abc'",
            "Date,Close\n2024-01-02,1\n2024-01-03,2,9\n": "more cells than the first line",
            "Date,Close\n2024-01-02,\n": "No observations",
            "Date,Close\n": "No observations",
            "Ticker,Date,Close\nMSFT,2024-01-02,1\nAAPL,2024-01-02,2\n": "several tickers",
            "Date,Adj Close,Close\n2024-01-02,5,10\n": "both Close and Adj Close",
            "Price,Adj Close,Close\nTicker,MSFT,MSFT\nDate,,\n2024-01-02,5,10\n": "both Close and Adj Close",
            "Date,Close,Close\n2024-01-02,5,10\n": "more than one Date or Close",
            "Date,Close\n2024-01-02 09:30:00,1\n2024-01-02 10:30:00,2\n": "several times for one day",
            "Date,Close\n2024-01-02,1\n".encode("utf-16"): "UTF-8",
            "Date,Close,x\n2024-01-02,1," + "a" * 200000 + "\n": "not a readable CSV",
        }
        for price in ("$10", "0", "-3", "inf", "-inf", "1e999", '"1,010.5"', "1_000", "10 USD", "N/A"):
            cases[f"Date,Close\n2024-01-02,{price}\n"] = "1 bad row.*unusable price.*no currency sign or thousands"
        for text, message in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.load(text)


    def test_harmless_extras_are_ignored(self):
        cases = (
            "\n\nDate,Close\n2024-01-02,10\n\n2024-01-03,11\n",
            "Date,Open,Close\n2024-01-02,1,10,\n2024-01-03,2,11,\n",
            "Date, Close\r\n2024-01-02, 10\r\n2024-01-03, 11\r\n",
            "\ufeffDate,Close\n2024-01-02,10\n2024-01-03,11\n",
            "Close,Ticker,Date\n10,MSFT,2024-01-02\n11,MSFT,2024-01-03\n",
            "Date,Close\n2024-01-03,11\n2024-01-02,10\n2024-01-04,\n2024-01-05,NaN\n",
            "Date,Close\n2024-01-02,9\n2024-01-03,11\n2024-01-02,10\n",
            "Price,Close,\nTicker,MSFT,\nDate,,\n2024-01-02,10,\n2024-01-03,11,\n",
            "Price,Close\nTicker,MSFT\n2024-01-02,10\n2024-01-03,11\n",
            "Date,Close\n2024-01-02 00:00:00-0500,10\n2024-01-03T00:00:00Z,11\n",
        )
        for text in cases:
            with self.subTest(text):
                frame = self.load(text)
                self.assertEqual([str(day) for day in frame.index], ["2024-01-02 00:00:00", "2024-01-03 00:00:00"])
                self.assertEqual(frame["Close"].tolist(), [10, 11])

    def test_the_command_shows_a_message_for_a_bad_file(self):
        errors = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(errors):
            path = Path(folder) / "prices.csv"
            path.write_text("Date,Close\n2024-01-02,$10\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                run_main("--csv", str(path))
        self.assertIn("1 bad row", errors.getvalue())


class AppSmokeTests(TestCase):
    def open_yahoo(self):
        st.cache_data.clear()
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        return app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=APP_SECONDS)

    def test_replay_numbers_match_an_independent_calculation(self):
        close = sample_prices()["Close"]
        values = close.to_numpy()
        returns = np.diff(np.log(values))
        days = np.arange(294, 420)  # The replay shows the last 30% of 420 rows.
        mean, std = returns[:293].mean(), returns[:293].std()
        windows = np.stack([(returns[day - 101:day - 1] - mean) / std for day in days])
        scaled = np.asarray(load_model()(windows[..., None].astype("float32"), training=False)).ravel()
        guesses = {"LSTM replay": values[days - 1] * np.exp(scaled * std + mean), "Previous close": values[days - 1]}

        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        traces = {trace["name"]: trace for trace in json.loads(app.get("plotly_chart")[1].proto.spec)["data"]}
        for name, guess in {"Observed close": values[days], **guesses}.items():
            y = traces[name]["y"]
            if isinstance(y, dict):
                y = np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
            np.testing.assert_allclose(y, guess, rtol=1e-6)
            self.assertEqual([str(x)[:10] for x in traces[name]["x"]], [f"{close.index[day]:%Y-%m-%d}" for day in days])
        for name, guess in guesses.items():
            errors = values[days] - guess
            row = app.table[0].value.loc[name].astype(float)
            self.assertAlmostEqual(row["MAE"], np.abs(errors).mean(), places=3)
            self.assertAlmostEqual(row["RMSE"], np.sqrt((errors ** 2).mean()), places=3)

    def test_a_loaded_ticker_is_shown_and_removed_when_the_next_load_fails(self):
        app = self.open_yahoo()
        app.text_input[0].set_value("  brk-b ")
        with mock.patch("sequence_modeling.download_history", return_value=sample_prices()) as download:
            app.button[0].click().run(timeout=APP_SECONDS)
        self.assertEqual(download.call_args.args[0], "BRK-B")
        self.assertLess(*download.call_args.args[1:])
        self.assertTrue(app.subheader[0].value.startswith("BRK-B"))
        app.text_input[0].set_value("OTHER")
        with mock.patch("sequence_modeling.download_history", side_effect=ValueError("failed")):
            app.button[0].click().run(timeout=APP_SECONDS)
        self.assertEqual(len(app.error), 1)
        app.run(timeout=APP_SECONDS)
        self.assertFalse(app.subheader or app.get("plotly_chart"))

    def test_wrong_input_never_starts_a_download(self):
        for ticker, start in (("NOT A TICKER", date(2020, 1, 1)), ("MSFT", None), ("MSFT", date.today())):
            app = self.open_yahoo()
            app.text_input[0].set_value(ticker)
            app.date_input[0].set_value(start)
            with self.subTest(ticker, start=start), mock.patch("sequence_modeling.download_history") as download:
                app.button[0].click().run(timeout=APP_SECONDS)
                self.assertFalse(app.exception)
                self.assertIn("a start date", app.error[0].value)
                download.assert_not_called()

    def test_a_model_that_cannot_load_shows_a_message(self):
        st.cache_resource.clear()
        with mock.patch("keras.models.load_model", side_effect=TypeError("input_axes")):
            app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        self.assertFalse(app.exception)
        self.assertIn("installed Keras cannot read", app.error[0].value)

    def test_offline_sample_loads_bundled_model_and_renders_both_charts(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        self.assertFalse(app.exception, [item.message for item in app.exception])
        self.assertFalse(app.error, [item.value for item in app.error])
        self.assertEqual(len(app.get("plotly_chart")), 2)
        self.assertTrue(any(item.value == "Historical model replay" for item in app.subheader))
        self.assertEqual(len(app.table), 1)
        self.assertEqual(list(app.table[0].value.index), ["LSTM replay", "Previous close"])
        self.assertEqual(list(app.table[0].value.columns), ["MAE", "RMSE"])
        self.assertIn("Previous close", app.get("plotly_chart")[1].proto.spec)

    def test_dates_reach_2000_and_stop_at_today(self):
        before = date.today()
        app = self.open_yahoo()
        after = date.today()  # Differs from `before` only when the test runs over midnight.
        for picker in app.date_input:
            self.assertLessEqual(picker.min, date(2000, 1, 1))
            self.assertTrue(before <= picker.max <= after)

    def test_shortest_replay(self):
        for rows, charts in ((101, 1), (102, 2)):
            frame = sample_prices().iloc[:rows]
            with self.subTest(rows), mock.patch("sequence_modeling.sample_prices", return_value=frame):
                app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
            self.assertFalse(app.exception or app.error)
            self.assertEqual(len(app.get("plotly_chart")), charts)

    def test_yahoo_errors_are_shown_as_they_are(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=APP_SECONDS)
        app.text_input[0].set_value("OTHER")
        failure = PriceDataError("other", "The download library failed: ImpersonateError.")
        with mock.patch("sequence_modeling.download_history", side_effect=failure):
            app.button[0].click().run(timeout=APP_SECONDS)
        self.assertEqual(len(app.error), 1)
        self.assertIn("ImpersonateError", app.error[0].value)
        self.assertNotIn("network", app.error[0].value)

    def test_unexpected_errors_do_not_blame_the_network(self):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=APP_SECONDS)
        app.sidebar.radio[0].set_value("Yahoo Finance").run(timeout=APP_SECONDS)
        app.text_input[0].set_value("CRASH")
        with mock.patch("sequence_modeling.download_history", side_effect=RuntimeError("x")):
            app.button[0].click().run(timeout=APP_SECONDS)
        self.assertIn("RuntimeError", app.error[0].value)
        self.assertNotIn("network", app.error[0].value)


class WebDemoTests(TestCase):
    """tests/web_demo.test.mjs checks the browser code against the same files."""

    def test_exported_files_match_the_bundled_model(self):
        self.assertEqual(MODEL_JSON.read_text(encoding="utf-8"), dump(export_model(load_model())))
        # The sample prices come from NumPy math, whose last digit differs on some systems
        # (seen on macOS), so the dates must match exactly and the prices to 12 digits.
        def parse(text):
            header, *rows = text.splitlines()
            return header, [row.split(",")[0] for row in rows], [float(row.split(",")[1]) for row in rows]

        stored, exported = parse(SAMPLE_CSV.read_text(encoding="utf-8")), parse(export_sample())
        self.assertEqual(stored[:2], exported[:2])
        np.testing.assert_allclose(exported[2], stored[2], rtol=1e-12)

    def test_reference_matches_the_bundled_model(self):
        model, frame = load_model(), sample_prices()
        reference = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
        for name, days in REFERENCE_DAYS.items():
            expected, actual = reference[name], reference_replay(model, frame.iloc[:days])
            self.assertEqual(expected["start"], actual["start"])
            np.testing.assert_allclose(actual["predictions"], expected["predictions"], rtol=1e-6)
            for method in ("lstm", "previous_close"):
                for error in ("mae", "rmse"):
                    self.assertAlmostEqual(actual[method][error], expected[method][error], places=4)

    def test_a_model_that_the_browser_cannot_run_is_refused(self):
        for layers in (
            [keras.layers.Dense(1)],
            [keras.layers.LSTM(2, activation="relu"), keras.layers.Dense(1)],
            [keras.layers.GRU(2), keras.layers.Dense(1)],
        ):
            model = keras.Sequential([keras.Input((LOOKBACK, 1)), *layers])
            with self.assertRaises(ValueError):
                export_model(model)

    def test_both_csv_readers_agree(self):
        cases = json.loads((ROOT / "tests" / "fixtures" / "csv_cases.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            for case in cases:
                path = Path(folder) / "prices.csv"
                path.write_bytes(case["text"].encode("utf-8"))
                with self.subTest(case["name"]):
                    if "error" in case:
                        with self.assertRaisesRegex(ValueError, case["error"]):
                            read_price_csv(path)
                    else:
                        close = read_price_csv(path)["Close"]
                        rows = [[f"{day:%Y-%m-%d}", value] for day, value in close.items()]
                        self.assertEqual(rows, case["rows"])
