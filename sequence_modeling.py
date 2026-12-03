"""Shared data preparation for the Streamlit demo and chronological benchmark."""

import csv
import io
import json
import re
import subprocess
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


LOOKBACK = 100
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "Models" / "neural_forecaster.keras"
DOWNLOADER = ROOT / "yahoo_prices.py"
DOWNLOAD_SECONDS = 120
UTC_OFFSET_RE = re.compile(r"(\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(?:Z|[+-]\d{2}:?\d{2})$")
TICKER_RE = re.compile(r"^[A-Z]{1,5}([.-][A-Z]{1,2})?$")


def load_model(path=MODEL_PATH):
    """Load the trusted, bundled Keras artifact without loading optimizer state."""
    from keras.models import load_model as keras_load_model

    return keras_load_model(path, compile=False, safe_mode=True)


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


def read_price_csv(path):
    """Load a Date/Close CSV, including files saved directly from yfinance."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        head = list(islice(csv.reader(file), 2))
    if not head or not head[0]:
        raise ValueError(f"{path} is empty.")
    options = {"encoding": "utf-8-sig", "index_col": 0, "float_precision": "round_trip"}
    ticker = None
    if len(head) == 2 and {head[0][0], head[1][0]} == {"Price", "Ticker"}:
        frame = pd.read_csv(path, header=[0, 1], **options)
        if head[0][0] == "Ticker":
            frame = frame.swaplevel(axis=1)
        tickers = list(dict.fromkeys(frame.columns.get_level_values(-1)))
        if len(tickers) != 1:
            raise ValueError(f"{path} holds several tickers ({', '.join(tickers)}). Save one ticker per file.")
        ticker = tickers[0]
    else:
        missing = [name for name in ("Date", "Close") if name not in head[0]]
        if missing:
            raise ValueError(
                f"{path} has no {' or '.join(missing)} column in its first line. "
                "Use a CSV with Date and Close columns, or one saved from yfinance."
            )
        options["index_col"] = "Date"
        frame = pd.read_csv(path, dtype={"Date": str}, **options)

    frame = frame.loc[frame.index.notna()]
    frame.index = frame.index.astype(str)
    bad = frame.index[local_dates(frame.index).isna()]
    if len(bad):
        raise ValueError(f"{path} has {len(bad)} unreadable date(s), first {bad[0]!r}. Use YYYY-MM-DD.")
    return clean_history(frame, ticker)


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
    result = result.loc[~result.index.isna()].sort_index()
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
    """Download in a separate process; yahoo_prices.py explains why."""
    if not TICKER_RE.fullmatch(ticker):
        raise PriceDataError("input", "Enter a ticker such as MSFT, AAPL, or BRK-B.")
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
        frame = pd.read_csv(io.StringIO(result.stdout), index_col=0, dtype={0: str},
                            float_precision="round_trip")
        return clean_history(frame, ticker)

    try:
        failure = json.loads(result.stdout)
    except ValueError:
        lines = result.stderr.strip().splitlines() or [f"exit code {result.returncode}"]
        failure = {"kind": "other", "detail": lines[-1]}
    kind, detail = failure["kind"], failure["detail"]
    messages = {
        "no_data": f"Yahoo Finance has no daily prices for {ticker} from {start} to {end}. "
                   "Check the ticker and the dates.",
        "rate_limit": "Yahoo Finance is limiting requests from this address. Wait a few minutes and try again.",
        "network": f"Could not reach Yahoo Finance. Check the network connection. ({detail})",
    }
    raise PriceDataError(kind, messages.get(kind, f"The download library failed: {detail}"))


def fit_scaler(close, end):
    """Fit only the supplied prefix; transform later observations separately."""
    values = np.asarray(close).reshape(-1, 1)
    return MinMaxScaler().fit(values[:end])


def windows_for_targets(values, targets, lookback=LOOKBACK):
    """Use exactly the observations preceding each target, not the target itself."""
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    targets = np.asarray(targets, dtype=int)
    if len(targets) == 0 or np.any(targets < lookback) or np.any(targets >= len(values)):
        raise ValueError("Each target needs a full preceding window and an observed outcome.")
    starts = targets[:, None] - lookback + np.arange(lookback)
    return values[starts][..., None], values[targets]


def predict_prices(model, inputs, scaler):
    """Run bounded batches without creating a separate tf.data prediction pool."""
    batches = [np.asarray(model(inputs[i:i + 128], training=False)) for i in range(0, len(inputs), 128)]
    return scaler.inverse_transform(np.concatenate(batches)).ravel()