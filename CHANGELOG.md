# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

## 0.1.0 - 2026-12-05

The first release. Compared with the project as it was in March 2026 (commit `28d8c3a`).

### Changed

- The license is now MIT. Before, it was GPL-3.0.
- The model now reads daily log returns instead of price levels. Returns are
  scaled with the training days only, so later prices cannot leak into the
  scaling, the training data or the trained model.
- The README now leads with a measured result: on 937 MSFT holdout days, the
  LSTM ties with simply using the previous close. All numbers are in
  `docs/results/msft-2000-2024.json`.
- A new bundled model, `Models/msft_return_lstm.keras`, replaces
  `Models/neural_forecaster.keras`. `Models/MODEL_CARD.md` says how it was made
  and what it cannot do, and a JSON file beside it records the settings,
  scores, versions and file fingerprints.
- The benchmark only names a winner when five or more seeds all agree by more
  than 2%. With fewer seeds it says "not enough seeds".
- Price files are checked more strictly: one ticker, one price per day, plain
  numbers above zero, and clear messages for bad rows.
- Yahoo downloads run in a separate process, so TensorFlow cannot break them,
  and errors say what really went wrong.
- The app compares the LSTM with the previous close and shows the error of
  both. The 30-day forecast is gone.
- The app no longer stops to ask for an email address the first time it runs.

### Added

- A browser demo in `docs/`, live at
  <https://0xmrpinheiro.github.io/lstm-equity-sequence-modeling/>. It runs the
  same model in plain JavaScript, and tests check that it gives the same
  guesses as Python.
- `constraints.txt`, with the exact package versions that passed the tests, so
  that installs are repeatable.
- Tests that need no internet.
- CI that runs them on Python 3.11, 3.12 and 3.13 on Linux, Windows and macOS,
  runs the README quick start, and checks the pinned packages for known
  security issues.

### Removed

- `runtime.txt`. Nothing read it; `.python-version` stays.
- `resave_model.py`, `test_model_load.py`, and the scikit-learn and tf_keras
  dependencies.
