"""Download one ticker's daily prices in a process that never loads TensorFlow.

On Linux, TensorFlow exports its own libcurl to the whole process. yfinance's
HTTP library (curl_cffi), if loaded later, then uses TensorFlow's libcurl
instead of its own, and every Yahoo request fails with ImpersonateError.
sequence_modeling.download_history therefore runs this file as a separate
process. It prints a CSV, or one JSON object that says what went wrong.
"""

import json
import os
import sys
import warnings

NO_DATA = {"YFTickerMissingError", "YFTzMissingError", "YFPricesMissingError"}
NETWORK = {"ConnectionError", "Timeout", "TimeoutError", "DNSError", "ProxyError", "SSLError"}


def classify(error):
    """Name the kind of failure, looking through the errors that caused it."""
    names, text, seen = set(), "", []
    while error is not None and error not in seen:
        seen.append(error)
        names |= {cls.__name__ for cls in type(error).__mro__}
        text += str(error)
        error = error.__cause__ or error.__context__
    if "YFRateLimitError" in names or "HTTP Error 429" in text:
        return "rate_limit"
    if names & NETWORK:
        return "network"
    if names & NO_DATA or "HTTP Error 404" in text:  # Yahoo answers 404 for an unknown ticker.
        return "no_data"
    return "other"


def fetch(ticker, start, end):
    import yfinance

    try:  # Newer 1.x releases hide errors unless this is set.
        yfinance.config.debug.hide_exceptions = False
    except AttributeError:
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return yfinance.Ticker(ticker).history(
            start=start, end=end, interval="1d", auto_adjust=True, raise_errors=True
        )


def main():
    # Keep library messages out of the CSV, even ones that bypass sys.stdout.
    output = open(os.dup(1), "w", encoding="utf-8", newline="")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    try:
        frame = fetch(*sys.argv[1:])
        if frame.empty:
            failure = {"kind": "no_data", "detail": ""}
        else:
            output.write(frame.to_csv(lineterminator="\n"))
            output.close()
            return 0
    except Exception as error:
        failure = {"kind": classify(error), "detail": f"{type(error).__name__}: {error}"[:300]}
    output.write(json.dumps(failure))
    output.close()
    return 1


if __name__ == "__main__":
    sys.exit(main())
