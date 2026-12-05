from __future__ import annotations

import argparse
from pathlib import Path
import traceback

import joblib
import numpy as np
import pandas as pd

from cnc_sonify.loader import (
    ParquetReadError,
    ParquetSource,
    SchemaError,
    default_channels,
)
from cnc_sonify.paths import resolve_input, resolve_output


DATA_DIR = Path("data/ideko")
MODEL_REL_PATH = DATA_DIR / "svr_threshold_model.joblib"


def _rolling_rms_1d(signal: np.ndarray, window: int) -> np.ndarray:
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return np.array([], dtype=np.float64)
    if window <= 1:
        return np.abs(sig)
    if sig.size < window:
        return np.array([np.sqrt(np.mean(sig ** 2))], dtype=np.float64)
    return np.sqrt(np.convolve(sig ** 2, np.ones(window) / window, mode="valid"))


def min_rolling_mean_rms(series_2var: np.ndarray, fs: float, win_sec: float) -> float:
    win = max(1, int(round(win_sec * fs))) if fs > 0 else 1
    magnitude = np.hypot(series_2var[:, 0], series_2var[:, 1])
    rolling = _rolling_rms_1d(magnitude, win)
    if rolling.size == 0:
        return 0.0
    if rolling.size < win or win <= 1:
        return float(np.min(rolling))
    return float(np.min(np.convolve(rolling, np.ones(win) / win, mode="valid")))


def extract_features(series_2var: np.ndarray, fs: float, win_sec: float) -> dict[str, float]:
    win = max(1, int(round(win_sec * fs))) if fs > 0 else 1
    v0, v1 = series_2var[:, 0], series_2var[:, 1]
    magnitude = np.hypot(v0, v1)
    r_mag = _rolling_rms_1d(magnitude, win)
    r_v0 = _rolling_rms_1d(v0, win)
    r_v1 = _rolling_rms_1d(v1, win)
    corr = (
        float(np.corrcoef(v0, v1)[0, 1])
        if len(v0) > 1 and np.std(v0) > 0 and np.std(v1) > 0 else 0.0
    )
    p25, p75 = np.percentile(r_mag, [25, 75])
    median = float(np.median(r_mag))
    return {
        "mag_mean": float(np.mean(magnitude)),
        "mag_std": float(np.std(magnitude)),
        "mag_p10": float(np.percentile(magnitude, 10)),
        "mag_p50": float(np.percentile(magnitude, 50)),
        "mag_p90": float(np.percentile(magnitude, 90)),
        "rms_min": float(np.min(r_mag)),
        "rms_p10": float(np.percentile(r_mag, 10)),
        "rms_median": median,
        "rms_max": float(np.max(r_mag)),
        "rms_iqr": float(p75 - p25),
        "rms_rel_iqr": float((p75 - p25) / (median + 1e-9)),
        "v0_rms_p10": float(np.percentile(r_v0, 10)),
        "v1_rms_p10": float(np.percentile(r_v1, 10)),
        "var_ratio_std": float((np.std(v1) + 1e-9) / (np.std(v0) + 1e-9)),
        "var_corr": corr,
    }


def resolve_bundle_path(bundle_path: Path | str) -> Path:
    raw = Path(bundle_path)
    candidates = [raw.resolve()]
    if not raw.is_absolute():
        candidates.extend([
            Path(resolve_output(raw)).resolve(),
            Path(resolve_input(raw)).resolve(),
        ])
    checked: list[Path] = []
    for candidate in candidates:
        if candidate not in checked:
            checked.append(candidate)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Model bundle not found. Checked:\n  "
        + "\n  ".join(map(str, checked))
        + "\nRun svr.py first."
    )


def predict_single_recording_threshold(
    model,
    data: np.ndarray,
    fs: float,
    win_sec: float,
    is_cropped: bool = False,
    safety_margin: float = 0.05,
    feature_names: list[str] | None = None,
) -> float:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError("Expected non-empty data with shape (n_samples, 2).")
    if not 0.0 <= safety_margin < 1.0:
        raise ValueError("safety_margin must be in [0.0, 1.0).")
    features = extract_features(arr, fs, win_sec)
    features.update({
        "is_cropped": 1.0 if is_cropped else 0.0,
        "sample_rate": float(fs),
        "duration_sec": float(len(arr) / fs) if fs > 0 else 0.0,
    })
    frame = pd.DataFrame([features])
    columns = feature_names or list(getattr(model, "feature_names_in_", frame.columns))
    prediction = max(0.0, float(model.predict(frame[columns])[0]))
    if is_cropped:
        min_rms = min_rolling_mean_rms(arr, fs, win_sec)
        prediction = min(prediction, max(0.0, min_rms * (1.0 - safety_margin)))
        if min_rms > 0 and prediction >= min_rms:
            prediction = float(np.nextafter(float(min_rms), 0.0))
    return float(prediction)


def predict_directory_thresholds(
    recordings_dir: Path,
    bundle_path: Path,
    is_cropped: bool = False,
    safety_margin: float = 0.05,
    debug: bool = False,
) -> pd.DataFrame:
    bundle = joblib.load(resolve_bundle_path(bundle_path))
    model = bundle["model"]
    win_sec = float(bundle["win_sec"])
    default_sr = float(bundle["default_sample_rate"])
    feature_names = bundle.get("feature_names")
    directory = Path(resolve_input(recordings_dir))
    results: list[dict] = []

    for parquet_path in sorted(directory.glob("*.parquet")):
        path = Path(resolve_input(parquet_path))
        try:
            src = ParquetSource(path)
        except ParquetReadError as exc:
            print(f"[skip] {exc.summary()}")
            if debug:
                print(exc.traceback_text)
            continue
        except (SchemaError, FileNotFoundError) as exc:
            print(f"[skip] {path}: {exc}")
            if debug:
                traceback.print_exc()
            continue
        if src.layout != "row":
            print(f"[skip] {path.name}: expected row layout, got {src.layout!r}")
            continue

        if src.layout != "row":
            print(f"[skip] {path.name}: expected row layout, got {src.layout!r}")
            continue
        raw_frame = pd.read_parquet(path)
        print(f"{path.name}: {src.n_recordings} recording(s)")
        for recording_index in range(src.n_recordings):
            try:
                rec = src.load(recording_index)
                if recording_index >= len(raw_frame):
                    raise IndexError("recording index is outside the parquet DataFrame")
                raw_row = raw_frame.iloc[recording_index]
                source_row_idx = int(raw_row.get("source_row_idx", recording_index))
                accel = [name for name in rec.channels if "acel" in name.lower()]
                x_name, y_name = default_channels(accel)
                x = np.asarray(rec.channels[x_name], dtype=np.float64)
                y = np.asarray(rec.channels[y_name], dtype=np.float64)
                n = min(len(x), len(y))
                if n == 0:
                    print(f"  [skip] row {recording_index}: empty accelerometer channels")
                    continue
                data = np.column_stack((x[:n], y[:n]))
                fs = float(rec.fs or default_sr)
                prediction = predict_single_recording_threshold(
                    model, data, fs, win_sec, is_cropped, safety_margin, feature_names
                )
            except (IndexError, SchemaError, ValueError, KeyError) as exc:
                print(f"  [skip] row {recording_index}: {exc}")
                if debug:
                    traceback.print_exc()
                continue

            results.append({
                "file": path.name,
                "file_stem": path.stem.removesuffix("_cropped"),
                "row_idx": recording_index,
                "source_row_idx": source_row_idx,
                "is_cropped": bool(is_cropped),
                "predicted_threshold": prediction,
            })
    return pd.DataFrame(results)


def export_predictions_df(
    predictions: pd.DataFrame, output_path: Path | str, fmt: str = "csv"
) -> Path:
    fmt = fmt.strip().lower()
    if fmt not in {"csv", "json"}:
        raise ValueError("fmt must be 'csv' or 'json'.")
    output = Path(resolve_output(output_path)).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        predictions.to_csv(output, index=False)
    else:
        predictions.to_json(output, orient="records", indent=2)
    print(f"Exported {len(predictions)} predictions to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict per-recording RMS thresholds with the trained SVR model."
    )
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "unprocessed")
    parser.add_argument("--model", type=Path, default=MODEL_REL_PATH)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "predicted_thresholds.csv")
    parser.add_argument("--format", choices=("csv", "json"), default="csv")
    parser.add_argument("--cropped", action="store_true")
    parser.add_argument("--safety-margin", type=float, default=0.05)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    predictions = predict_directory_thresholds(
        args.input_dir, args.model, is_cropped=args.cropped,
        safety_margin=args.safety_margin, debug=args.debug,
    )
    print(predictions.head())
    export_predictions_df(predictions, args.output, args.format)


if __name__ == "__main__":
    main()
