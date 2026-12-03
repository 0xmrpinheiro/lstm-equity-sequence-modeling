# Model card: msft_return_lstm.keras

**What it is.** A small neural network (two LSTM layers of 50 units, 30,651
parameters). It reads the last 100 daily returns of a stock and guesses the
next one. The app uses it to draw the replay chart.

**How good it is.** It ties with guessing that the price will not change. On
MSFT from 2021-02-02 to 2024-10-22 its average error was $3.629 a day. The
simple guess was off by $3.622. Do not trade on it.

## How it was made

```sh
python -m Models.neural_network_forecaster --ticker MSFT --start 2000-01-01 --end 2024-10-23 --seed 42 --output Models/msft_return_lstm.keras
```

| | |
| --- | --- |
| Data | MSFT adjusted daily closes from Yahoo Finance, 2000-01-03 to 2024-10-22, 6,241 rows |
| Training days | up to 2017-05-12 |
| Validation days (decide when to stop) | 2017-05-15 to 2021-02-01 |
| Holdout days (never used in training) | 2021-02-02 to 2024-10-22, 937 days |
| Scaling | mean and standard deviation of the training returns only |
| Training | at most 20 rounds, stops after 5 rounds without improvement; ran 13 |

[`msft_return_lstm.json`](msft_return_lstm.json) records the settings, scores,
package versions, code commit, and SHA-256 fingerprints of the model and of the
price file.

After training, we saved the file again with Keras 3.10.0 so that every Keras
version we allow can load it. The weights did not change, and neither did the
guesses. The record keeps the fingerprint of the original file.

The price file is not in this repository. Yahoo's prices differ by tiny amounts
from one download to the next, so a new download will not match the price
fingerprint. The scores did match to four digits when we trained again.

## Limits

- It saw one stock and one time span. Nothing here shows that it works on others.
- In the app, MSFT dates before 2021-02-02 were used to make the model.
- The app sets the scale from the first part of the prices you choose, so its
  numbers differ from the benchmark.
