"""Shared data preparation for the Streamlit demo and chronological benchmark."""

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


LOOKBACK = 100
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Models" / "msft_return_lstm.keras"
DOWNLOADER = ROOT / "yahoo_prices.py"
DOWNLOAD_SECONDS = 120
SMALLEST_STD = 1e-6
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})?)?", re.ASCII)
UTC_OFFSET_RE = re.compile(r"(\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(?:Z|[+-]\d{2}:?\d{2})$")
TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.&=^-]{0,14}$")
TICKER_EXAMPLES = "a Yahoo ticker such as MSFT, BRK-B, ^GSPC, BTC-USD, or 7203.T"


def load_model(path=MODEL_PATH):
    """Load the trusted, bundled Keras artifact without loading optimizer state."""
    from keras.models import load_model as keras_load_model

    try:
        return keras_load_model(path, compile=False, safe_mode=True)
    except TypeError as error:
        raise ValueError(
            f"The installed Keras cannot read {Path(path).name}. Install the versions in requirements.txt."
        ) from error


def sample_prices():
    """Make a deterministic, synthetic price path for offline demonstrations."""
    rng = np.random.default_rng(42)
    steps = np.arange(420)
    prices = 100 + 0.11 * steps + 4 * np.sin(steps / 14) + rng.normal(0, 1.2, len(steps))
    return pd.DataFrame(
        {"Close": prices}, index=pd.bdate_range("2023-01-02", periods=len(steps), name="Date")
    )


def local_dates(index):
    """Keep each row's own calendar date and drop its UTC offset.

    Text dates may mix offsets, because exports cross daylight-saving changes.
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.Index(index)
        if index.dtype == object:
            text = index.to_series().astype(str).str.strip()
            index = pd.Index(text.str.replace(UTC_OFFSET_RE, r"\1", regex=True))
        index = pd.DatetimeIndex(pd.to_datetime(index, errors="coerce"))
    return index.tz_localize(None)


def is_price(text):
    try:
        return "_" not in text and 0 < float(text) < float("inf")
    except ValueError:
        return False


def read_price_csv(path):
    """Read the Date and Close columns of a CSV, or of a file saved from yfinance."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            rows = [(reader.line_num, [cell.strip() for cell in row]) for row in reader]
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not UTF-8 text. Save it again as a UTF-8 CSV.") from error
    except csv.Error as error:
        raise ValueError(f"{path} is not a readable CSV file ({error}).") from error
    rows = [(line, row) for line, row in rows if any(row)]
    if not rows:
        raise ValueError(f"{path} is empty.")

    header, body = rows[0][1], rows[1:]
    if body and {header[0], body[0][1][0]} == {"Price", "Ticker"}:
        names, tickers = header[1:], body.pop(0)[1][1:]
        if header[0] == "Ticker":
            names, tickers = tickers, names
        header = ["Date", *names]
        if body and body[0][1][0] == "Date":
            body.pop(0)
    else:
        columns = [i for i, name in enumerate(header) if name.lower() in ("ticker", "symbol")]
        tickers = [row[i] for _, row in body for i in columns if i < len(row)]
    tickers = list(dict.fromkeys(filter(None, tickers)))
    if len(tickers) > 1:
        raise ValueError(f"{path} holds several tickers ({', '.join(tickers[:5])}). Save one ticker per file.")
    missing = [name for name in ("Date", "Close") if name not in header]
    if missing:
        raise ValueError(
            f"{path} has no {' or '.join(missing)} column in its first line. "
            "Use a CSV with Date and Close columns, or one saved from yfinance."
        )
    if header.count("Date") > 1 or header.count("Close") > 1:
        raise ValueError(f"{path} has more than one Date or Close column.")
    adjusted = [name for name in header if "adj" in name.lower() and "close" in name.lower()]
    if adjusted:
        raise ValueError(f"{path} has both Close and {adjusted[0]}. Keep the one you want and name it Close.")

    texts, closes, bad = [], [], []
    for line, row in body:
        row += [""] * (len(header) - len(row))
        day, close = row[header.index("Date")], row[header.index("Close")]
        if any(row[len(header):]):
            bad.append(f"line {line} has more cells than the first line")
        elif not DATE_RE.fullmatch(day) or pd.isna(pd.to_datetime(day[:10], format="%Y-%m-%d", errors="coerce")):
            bad.append(f"line {line} has an unreadable date: {day!r}")
        elif close.lower() in ("", "nan", "null"):
            continue
        elif not is_price(close):
            bad.append(f"line {line} has an unusable price: {close!r}")
        else:
            texts.append(day)
            closes.append(float(close))
    if bad:
        raise ValueError(
            f"{path} has {len(bad)} bad row(s). The first: {bad[0]}. Write dates as YYYY-MM-DD. "
            "Write prices as plain numbers above zero, such as 1234.5, with no currency sign or thousands separator."
        )
    days = [text[:10] for text in texts]
    if len(set(texts)) > len(set(days)):
        raise ValueError(f"{path} has several times for one day. Use one closing price per day.")
    return clean_history(pd.DataFrame({"Close": closes}, index=pd.Index(days, name="Date")))


def clean_history(frame, ticker=None):
    """Select the requested ticker and normalize the index and numeric columns."""
    if frame.empty:
        raise ValueError("No observations were returned.")
    if isinstance(frame.columns, pd.MultiIndex):
        tickers = frame.columns.get_level_values(-1)
        if ticker is None or ticker not in tickers:
            raise ValueError(f"The downloaded data does not contain {ticker}.")
        frame = frame.xs(ticker, axis=1, level=-1)

    if "Close" not in frame:
        raise ValueError("The input must include a Close column.")

    columns = [name for name in ("Open", "High", "Low", "Close", "Volume") if name in frame]
    result = frame.loc[:, columns].apply(pd.to_numeric, errors="coerce")
    result.index = local_dates(result.index)
    result = result.loc[~result.index.isna()].sort_index(kind="stable")
    result = result.loc[~result.index.duplicated(keep="last")]
    result = result.loc[np.isfinite(result["Close"]) & (result["Close"] > 0)]
    if result.empty:
        raise ValueError("No valid closing prices were available.")
    return result


class PriceDataError(ValueError):
    """A failed download, with the kind of failure and a message for the user."""

    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def download_history(ticker, start, end):
    """Download in a separate process; yahoo_prices.py explains why.

    On Windows, the time limit does not stop a program that the download started
    and left running. yfinance is not known to start any.
    """
    if not TICKER_RE.fullmatch(ticker):
        raise PriceDataError("input", f"Enter {TICKER_EXAMPLES}.")
    if start >= end:
        raise PriceDataError("input", "The end date must be after the start date.")
    command = [sys.executable, str(DOWNLOADER), ticker, str(start), str(end)]
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8",
                                errors="replace", timeout=DOWNLOAD_SECONDS, check=False)
    except subprocess.TimeoutExpired as error:
        raise PriceDataError(
            "timeout", f"Yahoo Finance did not answer within {DOWNLOAD_SECONDS} seconds. Try again."
        ) from error
    if result.returncode == 0:
        try:
            frame = pd.read_csv(io.StringIO(result.stdout), index_col=0, dtype={0: str},
                                float_precision="round_trip")
            return clean_history(frame, ticker)
        except ValueError as error:
            raise PriceDataError("other", f"The download gave no usable prices: {error}") from error

    try:
        failure = json.loads(result.stdout)
        kind, detail = failure["kind"], failure["detail"]
    except (ValueError, TypeError, KeyError):
        lines = result.stderr.strip().splitlines() or [f"exit code {result.returncode}"]
        kind, detail = "other", lines[-1]
    messages = {
        "no_data": f"Yahoo Finance has no daily prices for {ticker} from {start} to {end}. "
                   "Check the ticker and the dates.",
        "rate_limit": "Yahoo Finance is limiting requests from this address. Wait a few minutes and try again.",
        "network": f"Could not reach Yahoo Finance. Check the network connection. ({detail})",
    }
    raise PriceDataError(kind, messages.get(kind, f"The download library failed: {detail}"))


def log_returns(close):
    """Return k is the log change from close k to close k + 1."""
    return np.diff(np.log(np.asarray(close, dtype=float)))


def fit_standardizer(returns, end):
    """Mean and standard deviation of the first `end` returns only."""
    mean, std = float(np.mean(returns[:end])), float(np.std(returns[:end]))
    if not SMALLEST_STD < std < np.inf:
        raise ValueError("The training prices never change, or grow at a fixed rate, so there is nothing to model.")
    return mean, std


def return_windows(close, targets, mean, std, lookback=LOOKBACK):
    """Standardized returns that lead up to each target close, and the return into it."""
    scaled = (log_returns(close) - mean) / std
    # The return into close t is return t - 1. Its window ends with the return into close t - 1.
    return windows_for_targets(scaled, np.asarray(targets, dtype=int) - 1, lookback)


def windows_for_targets(values, targets, lookback=LOOKBACK):
    """Use exactly the observations preceding each target, not the target itself."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    targets = np.asarray(targets, dtype=int)
    if len(targets) == 0 or np.any(targets < lookback) or np.any(targets >= len(values)):
        raise ValueError("Each target needs a full preceding window and an observed outcome.")
    starts = targets[:, None] - lookback + np.arange(lookback)
    return values[starts][..., None], values[targets]


def predict_prices(model, inputs, previous_close, mean, std):
    """Forecast a return, then apply it to the previous close.

    Runs bounded batches without creating a separate tf.data prediction pool.
    """
    batches = [np.asarray(model(inputs[i:i + 128], training=False)) for i in range(0, len(inputs), 128)]
    forecast = np.concatenate(batches).ravel().astype(float) * std + mean
    return np.asarray(previous_close, dtype=float) * np.exp(forecast)


def price_errors(actual, forecast):
    """Mean absolute error and root mean squared error, in price units."""
    errors = np.asarray(actual, dtype=float) - np.asarray(forecast, dtype=float)
    return {"mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2)))}


def replay(model, close):
    """Guess each of the last days (30% of them, at most 200) from the days before it."""
    start = max(LOOKBACK + 1, int(len(close) * 0.70), len(close) - 200)
    targets = np.arange(start, len(close))
    # Only prices before the replay set its scale.
    mean, std = fit_standardizer(log_returns(close), start - 1)
    inputs, _ = return_windows(close, targets, mean, std)
    actual, previous = close.to_numpy()[targets], close.to_numpy()[targets - 1]
    predictions = predict_prices(model, inputs, previous, mean, std)
    return {
        "start": start,
        "mean": mean,
        "std": std,
        "actual": actual,
        "previous": previous,
        "predictions": predictions,
        "lstm": price_errors(actual, predictions),
        "previous_close": price_errors(actual, previous),
    }
