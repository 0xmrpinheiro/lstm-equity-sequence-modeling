# LSTM Equity Sequence Modeling

**Can a small LSTM guess tomorrow's closing price better than just using
today's close? In our test, no. They tie.**

We trained the LSTM five times on MSFT prices, with five random seeds, and
tested it on 937 days it had never seen (2021-02-02 to 2024-10-22):

| Method | Average error (MAE) | RMSE | MAE compared with previous close |
| --- | --- | --- | --- |
| Previous close (guess no change) | $3.622 | $4.770 | 1.0000 |
| Drift (guess the average change in the training years) | $3.621 | $4.768 | 0.9997 |
| LSTM, seed 41 | $3.625 | $4.763 | 1.0008 |
| LSTM, seed 42 | $3.629 | $4.770 | 1.0018 |
| LSTM, seed 43 | $3.621 | $4.766 | 0.9998 |
| LSTM, seed 44 | $3.624 | $4.766 | 1.0005 |
| LSTM, seed 45 | $3.620 | $4.763 | 0.9995 |

In the last column, below 1 is better than the previous close. The LSTM lands
between 0.9995 and 1.0018. We would only name a winner if all five were more
than 2% better or worse. With fewer than five seeds, the benchmark always says
"not enough seeds". This is one stock and one time span.
[All numbers](docs/results/msft-2000-2024.json) ·
[How to repeat the test](#repeat-the-test)

**[Try it in your browser](https://0xmrpinheiro.github.io/lstm-equity-sequence-modeling/)**
with made-up prices or your own CSV file. The model runs on your computer and
your file is not uploaded. To load prices by ticker, run the Python app below.

[![The browser demo: made-up closing prices, then a chart of the observed close, the previous close and the LSTM](docs/web-demo.png)](https://0xmrpinheiro.github.io/lstm-equity-sequence-modeling/)

## Quick start

This runs the Python app on your computer. It starts with made-up prices and,
once installed, needs no internet.

Use **Python 3.12** on 64-bit Windows or Linux, or on Apple Silicon macOS,
matching [`.python-version`](.python-version).
Install the dependencies from [`requirements.txt`](requirements.txt).

```sh
git clone https://github.com/0xmrpinheiro/lstm-equity-sequence-modeling.git
cd lstm-equity-sequence-modeling
```

**macOS / Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Choose **Yahoo Finance** in the sidebar to load
adjusted daily prices for a ticker, such as MSFT, BRK-B, ^GSPC, BTC-USD, or
7203.T. The end date itself is not included.

![The Python app: made-up closing prices, then a chart of the observed close, the previous close and the LSTM, with an error table](docs/lstm-demo.png)

## The demo is not the test

The demo chart compares the bundled LSTM with the previous close and shows the
error of both. It is only an illustration: the model was trained on MSFT, so it
may have seen the prices on screen, and the made-up prices are easier to guess
than real ones. The table above is the fair test.
The [model card](Models/MODEL_CARD.md) says how the bundled model was made.

## Repeat the test

Run these from the repository folder. First turn on the virtual environment:
`source .venv/bin/activate` (macOS, Linux) or `.\.venv\Scripts\Activate.ps1`
(Windows PowerShell).

A quick offline check with made-up prices:

```sh
python -m Models.neural_network_forecaster --sample --epochs 1
```

The test in the table above (it took about 30 minutes on 4 CPU cores):

```sh
python -m Models.neural_network_forecaster --ticker MSFT --start 2000-01-01 --end 2024-10-23 --seed 41 42 43 44 45 --metrics-json results.json --save-csv prices.csv
```

`--metrics-json` saves the scores after each seed, so a stopped run keeps the
seeds that finished. `--save-csv` saves the exact prices used, so you can run
again on the same data:

```sh
python -m Models.neural_network_forecaster --csv prices.csv --seed 41 42 43 44 45
```

`--csv` reads a file with `Date` and `Close` columns, or one saved from
yfinance (`download` or `Ticker.history`). The file must have:

- one ticker, and one closing price per day
- dates like `2024-01-31` (a time after the date is ignored)
- prices as plain numbers above zero, like `1234.5`: no `$` and no `1,234.5`
- no second, adjusted close column

A day with an empty price is skipped. If the same date appears twice, the last
row counts. Any other bad row stops the run, and the message says how many
there are. Existing files are never overwritten.

Your numbers may differ a little from ours. Yahoo's prices change by tiny
amounts between downloads, and dollar errors shift after each new dividend. The
price file is not published here, only its SHA-256 fingerprint. It lets us
check our own file; your download will not match it.

How the test works:

1. Split the days in order: the first 70% for training, the next 15% for
   deciding when to stop, the last 15% (the holdout) for the score.
2. Turn prices into daily log returns. Scale them with the mean and standard
   deviation of the training returns only.
3. Each guess uses the 100 returns before that day. The guessed return is
   applied to the previous close to get a price.
4. Compare the errors on the holdout. Earlier holdout days may be used to
   guess later ones, so this is always a one-day-ahead guess.

The benchmark never changes the bundled model. To keep a model you train, pass
`--output` with a new `.keras` path and one seed. A `.json` file beside it
records how it was made. Scores on the made-up prices only show that the code
runs: their noise averages out by design, so a model can beat the previous
close there. Nothing here is investment advice.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests need no internet. They check, among other things, that changing
holdout prices never changes the scaling, the training data or the trained
model.

The browser demo is plain JavaScript in [`docs`](docs), with nothing to install
or build. Its tests check that it gives the same guesses as the Python model
and reads CSV files the same way. They need Node 22 or newer:

```sh
node --test tests/web_demo.test.mjs tests/web_page.test.mjs
```

After changing the bundled model, write the browser's copy again:

```sh
python -m Models.export_web_demo
```

Licensed under [GPL-3.0](LICENSE).
