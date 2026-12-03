"""Write the files that the browser demo in docs/ reads, and the numbers its tests compare with.

Run it from the repository folder after changing the bundled model:

    python -m Models.export_web_demo
"""

import base64
import hashlib
import json

import numpy as np

from sequence_modeling import (
    LOOKBACK,
    MODEL_PATH,
    ROOT,
    load_model,
    replay,
    sample_prices,
)


MODEL_JSON = ROOT / "docs" / "model.json"
SAMPLE_CSV = ROOT / "docs" / "sample.csv"
REFERENCE_JSON = ROOT / "tests" / "fixtures" / "web_reference.json"
# 70% of 170 is just below 119 in floating point.
REFERENCE_DAYS = {"sample": 420, "short": 130, "rounding": 170}


def encode(array):
    """Shape and little-endian 32-bit floats as base64 text."""
    values = np.asarray(array, dtype="<f4")
    return {"shape": list(values.shape), "data": base64.b64encode(values.tobytes()).decode("ascii")}


def export_model(model):
    """The weights of LSTM layers followed by one dense output. Anything else is refused."""
    layers = []
    for layer in model.layers:
        kind, config = type(layer).__name__, layer.get_config()
        if kind in ("InputLayer", "Dropout"):
            continue
        if kind == "LSTM":
            supported = (
                config["activation"] == "tanh"
                and config["recurrent_activation"] == "sigmoid"
                and config["use_bias"]
                and not config["go_backwards"]
                and not config["stateful"]
            )
            names = ("kernel", "recurrent", "bias")
        else:
            supported = kind == "Dense" and config["units"] == 1 and config["activation"] == "linear"
            names = ("kernel", "bias")
        if not supported:
            raise ValueError(f"The browser demo cannot run the layer {layer.name} ({kind}).")
        weights = {name: encode(array) for name, array in zip(names, layer.get_weights(), strict=True)}
        layers.append({"type": kind, **weights})
    if [layer["type"] for layer in layers] != ["LSTM", "LSTM", "Dense"]:
        raise ValueError("The browser demo needs two LSTM layers and one dense layer.")
    return {
        "source": MODEL_PATH.name,
        "source_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "lookback": LOOKBACK,
        "layers": layers,
    }


def export_sample():
    frame = sample_prices()
    rows = [f"{day:%Y-%m-%d},{float(close)!r}" for day, close in frame["Close"].items()]
    return "\n".join(["Date,Close", *rows]) + "\n"


def reference_replay(model, frame):
    result = replay(model, frame["Close"])
    del result["actual"], result["previous"]
    return {**result, "predictions": result["predictions"].tolist()}


def dump(value):
    return json.dumps(value, indent=1) + "\n"


def main():
    model = load_model()
    REFERENCE_JSON.parent.mkdir(exist_ok=True)
    frame = sample_prices()
    reference = {name: reference_replay(model, frame.iloc[:days]) for name, days in REFERENCE_DAYS.items()}
    for path, text in (
        (MODEL_JSON, dump(export_model(model))),
        (SAMPLE_CSV, export_sample()),
        (REFERENCE_JSON, dump(reference)),
    ):
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"Wrote {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
