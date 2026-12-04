"""Train fresh LSTMs and compare them with the previous close on a holdout."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from sequence_modeling import (
    LOOKBACK,
    ROOT,
    download_history,
    fit_standardizer,
    log_returns,
    predict_prices,
    price_errors,
    read_price_csv,
    return_windows,
    sample_prices,
)

# A winner is named only if every seed is better (or worse) by more than this.
WINNER_MARGIN = 0.02
MIN_SEEDS = 5


@dataclass
class Holdout:
    mean: float
    std: float
    train_end: int
    validation_end: int
    train: tuple
    validation: tuple
    test_indices: np.ndarray
    test: tuple


@dataclass
class BenchmarkRun:
    model: object
    seed: int
    epochs_run: int
    validation_loss: float
    holdout: Holdout
    predictions: dict
    metrics: dict


def prepare_holdout(close, lookback=LOOKBACK):
    """Split targets 70/15/15 by time and fit the standardizer on training returns only."""
    count = len(close)
    train_end = int(count * 0.70)
    validation_end = int(count * 0.85)
    first_target = lookback + 1
    if train_end <= first_target or validation_end <= train_end or validation_end >= count:
        raise ValueError(f"Not enough rows for a {lookback}-return window and a 70/15/15 split.")

    # The last training return ends at close train_end - 1.
    mean, std = fit_standardizer(log_returns(close), train_end - 1)
    test_indices = np.arange(validation_end, count)
    train, validation, test = (
        return_windows(close, targets, mean, std, lookback)
        for targets in (np.arange(first_target, train_end), np.arange(train_end, validation_end), test_indices)
    )
    return Holdout(mean, std, train_end, validation_end, train, validation, test_indices, test)


def benchmark(close, epochs, seed=42, verbose=0):
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(seed)
    data = prepare_holdout(close)
    model = keras.Sequential([
        keras.Input(shape=(LOOKBACK, 1)),
        keras.layers.LSTM(50, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(50),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    def dataset(split, shuffle=False):
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        rows = tf.data.Dataset.from_tensor_slices(split)
        if shuffle:
            rows = rows.shuffle(len(split[0]), seed=seed)
        return rows.batch(32).with_options(options)

    history = model.fit(
        dataset(data.train, shuffle=True), validation_data=dataset(data.validation),
        epochs=epochs, verbose=verbose, shuffle=False,  # The training dataset shuffles itself.
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )],
    )

    values = close.to_numpy()
    actual, previous = values[data.test_indices], values[data.test_indices - 1]
    predictions = {
        "LSTM": predict_prices(model, data.test[0], previous, data.mean, data.std),
        "Previous close": previous,
        "Drift": previous * np.exp(data.mean),
    }
    metrics = {name: price_errors(actual, forecast) for name, forecast in predictions.items()}
    validation_loss = min(history.history["val_loss"])
    return BenchmarkRun(model, seed, len(history.epoch), validation_loss, data, predictions, metrics)


def verdict(ratios, margin=WINNER_MARGIN):
    """Name a winner only if enough seeds all agree by more than the margin."""
    if len(ratios) < MIN_SEEDS:
        return "not enough seeds"
    if max(ratios) < 1 - margin:
        return "LSTM better"
    if min(ratios) > 1 + margin:
        return "previous close better"
    return "no clear difference"


def price_csv_bytes(close):
    """The exact bytes --save-csv writes and the data hash covers."""
    frame = close.rename("Close").rename_axis("Date").to_frame()
    return frame.to_csv(lineterminator="\n").encode("utf-8")


def code_commit():
    """The git commit of this checkout, or None if this folder is not the top of one."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              encoding="utf-8", errors="replace", check=True).stdout.strip()

    try:
        if not os.path.samefile(git("rev-parse", "--show-toplevel"), ROOT):
            return None
        commit = git("rev-parse", "HEAD")
        return commit + ("-modified" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize(source, close, runs, max_epochs, seeds, commit):
    """Collect everything needed to check or repeat a benchmark in one dictionary."""
    data = runs[0].holdout
    baselines = {name: scores for name, scores in runs[0].metrics.items() if name != "LSTM"}
    base = baselines["Previous close"]
    rows, ratios = [], []
    for run in runs:
        scores = run.metrics["LSTM"]
        ratios.append(scores["mae"] / base["mae"])
        rows.append({
            "seed": run.seed, "epochs_run": run.epochs_run, "validation_loss": run.validation_loss, **scores,
            "mae_ratio": ratios[-1], "rmse_ratio": scores["rmse"] / base["rmse"],
        })

    def day(position):
        return f"{close.index[position]:%Y-%m-%d}"

    return {
        "source": source,
        "data": {
            "rows": len(close), "first": day(0), "last": day(-1),
            "close_csv_sha256": hashlib.sha256(price_csv_bytes(close)).hexdigest(),
        },
        "split": {
            "training_ends": day(data.train_end - 1), "validation_ends": day(data.validation_end - 1),
            "holdout_starts": day(data.validation_end), "holdout_ends": day(-1),
            "holdout_observations": len(data.test_indices),
        },
        "settings": {
            "lookback_returns": LOOKBACK, "seeds": seeds, "max_epochs": max_epochs, "batch_size": 32,
            "early_stopping_patience": 5, "winner_margin": WINNER_MARGIN,
        },
        "standardizer": {"mean": data.mean, "std": data.std},
        "baselines": baselines,
        "lstm_runs": rows,
        "summary": {
            "mae_ratio_min": min(ratios), "mae_ratio_median": float(np.median(ratios)),
            "mae_ratio_max": max(ratios), "verdict": verdict(ratios),
        },
        "code_commit": commit,
        "versions": {
            "python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("tensorflow", "keras", "numpy", "pandas", "yfinance")},
        },
    }


def print_summary(result):
    data, split, baselines = result["data"], result["split"], result["baselines"]
    print(f"Data: {data['rows']} rows, {data['first']} to {data['last']}")
    print(f"Training ends: {split['training_ends']}")
    print(f"Validation ends: {split['validation_ends']}")
    print(f"Holdout: {split['holdout_starts']} to {split['holdout_ends']} "
          f"({split['holdout_observations']} observations)")
    for run in result["lstm_runs"]:
        print(f"LSTM (seed {run['seed']}): MAE={run['mae']:.4f}, RMSE={run['rmse']:.4f}, "
              f"MAE ratio={run['mae_ratio']:.4f}")
    for name, scores in baselines.items():
        print(f"{name}: MAE={scores['mae']:.4f}, RMSE={scores['rmse']:.4f}")
    summary = result["summary"]
    print(f"LSTM error divided by previous-close error: {summary['mae_ratio_min']:.4f} to "
          f"{summary['mae_ratio_max']:.4f} (below 1 means the LSTM did better).")
    print(f"Result: {summary['verdict']}.")
    if len(result["lstm_runs"]) < MIN_SEEDS:
        print(f"Warning: use at least {MIN_SEEDS} seeds before trusting this result.")


def iso_date(text):
    try:
        if len(text) == 10:
            return date.fromisoformat(text)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"{text!r} is not a date such as 2024-01-31")


def json_bytes(value):
    return (json.dumps(value, indent=2) + "\n").encode("utf-8")


def write_new(path, data):
    # On Windows, mode "x" follows a link to a missing file.
    if path.is_symlink():
        raise FileExistsError(path)
    with open(path, "xb") as file:
        file.write(data)


def check_new_files(outputs):
    """Create and remove every output file, so that a bad path stops the run before training."""
    made = []
    try:
        for name, path in outputs:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                write_new(path, b"")
            except FileExistsError as error:
                raise ValueError(f"{name} must be a new file, and {path} exists or is used twice") from error
            except OSError as error:
                raise ValueError(f"{name} cannot write {path} ({error.strerror})") from error
            made.append(path)
    finally:
        for path in made:
            path.unlink()


def save_scores(path, result, first):
    """Create the file after the first seed, then update that same file after each later one."""
    with open(path, "xb" if first else "r+b") as file:
        file.write(json_bytes(result))
        file.truncate()


def save_model(model, path, result):
    with tempfile.TemporaryDirectory() as folder:
        model.save(Path(folder) / path.name)
        data = (Path(folder) / path.name).read_bytes()
    write_new(path, data)
    digest = hashlib.sha256(data).hexdigest()
    record = {"model_file": path.name, "model_sha256": digest, **result}
    write_new(path.with_suffix(".json"), json_bytes(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--sample", action="store_true", help="Use the synthetic offline data.")
    source.add_argument("--csv", type=Path, help="Read a CSV with Date and Close columns, or a yfinance export.")
    source.add_argument("--ticker", help="Download daily adjusted prices with yfinance.")
    parser.add_argument("--start", type=iso_date, default="2000-01-01", help="First day, as YYYY-MM-DD.")
    parser.add_argument("--end", type=iso_date, default="2024-10-23", help="Day after the last one, as YYYY-MM-DD.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, nargs="+", default=[42],
                        help="One or more random seeds. Each one trains a separate model.")
    parser.add_argument("--metrics-json", type=Path, help="New file for the scores of every seed.")
    parser.add_argument("--save-csv", type=Path, help="New file for the exact Date and Close values used.")
    parser.add_argument("--output", type=Path,
                        help="New .keras file for the trained model. A .json file beside it records how it was made.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if min(args.seed) < 0 or max(args.seed) >= 2**32 or len(set(args.seed)) != len(args.seed):
        parser.error("--seed needs different whole numbers from 0 to 4294967295")
    outputs = [("--metrics-json", args.metrics_json), ("--save-csv", args.save_csv)]
    if args.output:
        if args.output.suffix != ".keras":
            parser.error("--output must be a .keras file")
        if len(args.seed) != 1:
            parser.error("--output saves one model, so give one --seed")
        outputs += [("--output", args.output), ("The record beside --output", args.output.with_suffix(".json"))]

    commit, result = code_commit(), None
    try:
        check_new_files([(name, path) for name, path in outputs if path])
        if args.sample:
            history = sample_prices()
            origin = {"kind": "synthetic sample"}
            print("Source: synthetic sample (not market performance)")
            print("Note: its noise averages out by design, so a model can beat the previous close here.")
        elif args.csv:
            history = read_price_csv(args.csv)
            origin = {"kind": "csv"}
            print(f"Source: {args.csv}")
        else:
            ticker = args.ticker.strip().upper()
            history = download_history(ticker, args.start, args.end)
            origin = {
                "kind": "Yahoo Finance adjusted daily closes", "ticker": ticker, "start": str(args.start),
                "end_exclusive": str(args.end), "downloaded": f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}",
            }
            print(f"Source: Yahoo Finance adjusted daily closes for {ticker}")
        close = history["Close"]
        if args.save_csv:
            write_new(args.save_csv, price_csv_bytes(close))
        runs = []
        for seed in args.seed:
            print(f"Training with seed {seed}")
            runs.append(benchmark(close, args.epochs, seed, verbose=2))
            result = summarize(origin, close, runs, args.epochs, args.seed, commit)
            if args.output:
                save_model(runs[0].model, args.output, result)
            if args.metrics_json:
                save_scores(args.metrics_json, result, first=len(runs) == 1)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        parser.exit(130, "Stopped early.\n")
    finally:
        if result:
            print_summary(result)


if __name__ == "__main__":
    main()
