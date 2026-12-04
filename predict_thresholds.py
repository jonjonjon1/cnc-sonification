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
from preprocess import (
    _fmt_vars,
    _resolve_channel,
    iter_segment_rows,
)

DATA_DIR = "data/ideko"
MODEL_REL_PATH = f"{DATA_DIR}/svr_threshold_model.joblib"
DEBUG = False


def _rolling_rms_1d(signal: np.ndarray, window: int) -> np.ndarray:
    """Compute rolling RMS over a 1D signal."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return np.array([], dtype=np.float64)
    if window <= 1:
        return np.abs(sig)
    if sig.size < window:
        return np.array([np.sqrt(np.mean(sig**2))], dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / window
    return np.sqrt(np.convolve(sig**2, kernel, mode="valid"))


def min_rolling_mean_rms(series_2var: np.ndarray, fs: float, win_sec: float) -> float:
    """Return the minimum rolling mean RMS across a 2-variable time series."""
    win = max(1, int(round(win_sec * fs))) if fs > 0 else 1
    mag = np.hypot(series_2var[:, 0], series_2var[:, 1])
    r_rms = _rolling_rms_1d(mag, win)
    if r_rms.size == 0:
        return 0.0
    if r_rms.size < win or win <= 1:
        return float(np.min(r_rms))
    r_mean_rms = np.convolve(r_rms, np.ones(win, dtype=np.float64) / win, mode="valid")
    return float(np.min(r_mean_rms))


def extract_features(series_2var: np.ndarray, fs: float, win_sec: float) -> dict[str, float]:
    """Extract summary features from a (n, 2) time series."""
    win = max(1, int(round(win_sec * fs))) if fs > 0 else 1
    v0 = series_2var[:, 0]
    v1 = series_2var[:, 1]
    mag = np.hypot(v0, v1)

    r_mag = _rolling_rms_1d(mag, win)
    r_v0 = _rolling_rms_1d(v0, win)
    r_v1 = _rolling_rms_1d(v1, win)

    corr = (
        float(np.corrcoef(v0, v1)[0, 1])
        if len(v0) > 1 and np.std(v0) > 0 and np.std(v1) > 0
        else 0.0
    )
    rms_p25 = float(np.percentile(r_mag, 25))
    rms_p75 = float(np.percentile(r_mag, 75))
    rms_med = float(np.median(r_mag))

    return {
        "mag_mean": float(np.mean(mag)),
        "mag_std": float(np.std(mag)),
        "mag_p10": float(np.percentile(mag, 10)),
        "mag_p50": float(np.percentile(mag, 50)),
        "mag_p90": float(np.percentile(mag, 90)),
        "rms_min": float(np.min(r_mag)),
        "rms_p10": float(np.percentile(r_mag, 10)),
        "rms_median": rms_med,
        "rms_max": float(np.max(r_mag)),
        "rms_iqr": rms_p75 - rms_p25,
        "rms_rel_iqr": float((rms_p75 - rms_p25) / (rms_med + 1e-9)),
        "v0_rms_p10": float(np.percentile(r_v0, 10)),
        "v1_rms_p10": float(np.percentile(r_v1, 10)),
        "var_ratio_std": float((np.std(v1) + 1e-9) / (np.std(v0) + 1e-9)),
        "var_corr": corr,
    }


def resolve_bundle_path(bundle_path: Path | str) -> Path:
    """Resolve a model bundle path and raise a clear error if it does not exist."""
    raw = Path(bundle_path)
    candidates = [raw.resolve()]
    if not raw.is_absolute():
        candidates.append(Path(resolve_output(raw)).resolve())
        candidates.append(Path(resolve_input(raw)).resolve())

    seen: list[Path] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.append(candidate)
        if candidate.exists():
            return candidate

    checked_str = "\n  ".join(str(p) for p in seen)
    raise FileNotFoundError(
        f"Model bundle not found. Checked:\n  {checked_str}\n"
        "Run svr.py first so the model bundle is written before inference."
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
    """Predict an RMS threshold for a single (n, 2) recording."""
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError(
            "Expected `data` to be a non-empty 2D array with shape (n_samples, 2)."
        )
    if not (0.0 <= safety_margin < 1.0):
        raise ValueError("`safety_margin` must be in [0.0, 1.0).")

    feats = extract_features(arr, fs=fs, win_sec=win_sec)
    feats["is_cropped"] = 1.0 if is_cropped else 0.0
    feats["sample_rate"] = float(fs)
    feats["duration_sec"] = float(arr.shape[0] / fs) if fs > 0 else 0.0

    X_new = pd.DataFrame([feats])
    cols = feature_names or list(getattr(model, "feature_names_in_", X_new.columns))
    X_new = X_new[cols]

    pred = max(0.0, float(model.predict(X_new)[0]))

    if is_cropped:
        min_r_rms = min_rolling_mean_rms(arr, fs=fs, win_sec=win_sec)
        upper_bound = max(0.0, float(min_r_rms) * (1.0 - safety_margin))
        pred = min(pred, upper_bound)
        if min_r_rms > 0.0 and pred >= min_r_rms:
            pred = float(np.nextafter(float(min_r_rms), 0.0))

    return float(pred)


def predict_directory_thresholds(
    recordings_dir: Path,
    bundle_path: Path,
    is_cropped: bool = False,
    safety_margin: float = 0.05,
) -> pd.DataFrame:
    """Load saved joblib model and predict thresholds for all recordings in a directory."""
    resolved_bundle = resolve_bundle_path(bundle_path)
    bundle = joblib.load(resolved_bundle)

    model = bundle["model"]
    win_sec = float(bundle["win_sec"])
    default_sr = float(bundle["default_sample_rate"])
    feature_names = bundle.get("feature_names")

    results: list[dict] = []
    recordings_dir = Path(resolve_input(recordings_dir))

    for src_path in sorted(recordings_dir.glob("*.parquet")):
        path = Path(resolve_input(src_path))
        try:
            src = ParquetSource(path)
        except ParquetReadError as exc:
            print(f"[skip] {exc.summary()}")
            if DEBUG:
                print(exc.traceback_text)
            continue
        except SchemaError as exc:
            print(f"[skip] {path}\n       {exc}")
            if DEBUG:
                traceback.print_exc()
            continue
        except FileNotFoundError:
            print(f"[skip] {path}: file not found")
            continue

        raw_df = pd.read_parquet(path)

        for seg_idx, row_idx in iter_segment_rows(src._segments):
            try:
                rec = src.load(row_idx)
            except (IndexError, SchemaError) as exc:
                print(f"  [skip] seg {seg_idx}, row {row_idx}: {exc}")
                continue

            status = rec.status
            if DEBUG:
                print(
                    f"  using seg {seg_idx}, row {row_idx} of {src.n_recordings - 1} · tool={status}"
                    + (f" (break={rec.defective_raw!r})" if status == "unknown" else "")
                )
                print(f"  cutting variables: {_fmt_vars(rec.variables)}")

            orig_row = raw_df.iloc[row_idx].to_dict()
            row_sr = float(orig_row.get("sample_freq") or default_sr)

            accel_channels = [name for name in rec.channels if "acel" in name.lower()]
            x_col, y_col = default_channels(accel_channels)
            _resolve_channel(rec, x_col, "x axis")
            _resolve_channel(rec, y_col, "y axis")

            x_axis = np.asarray(rec.channels[x_col], dtype=np.float64)
            y_axis = np.asarray(rec.channels[y_col], dtype=np.float64)
            n = min(len(x_axis), len(y_axis))
            if n == 0:
                continue

            data = np.column_stack([x_axis[:n], y_axis[:n]]).astype(np.float64)
            pred_thresh = predict_single_recording_threshold(
                model=model,
                data=data,
                fs=row_sr,
                win_sec=win_sec,
                is_cropped=is_cropped,
                safety_margin=safety_margin,
                feature_names=feature_names,
            )

            results.append(
                {
                    "file": path.name,
                    "seg_idx": seg_idx,
                    "row_idx": row_idx,
                    "is_cropped": is_cropped,
                    "predicted_threshold": pred_thresh,
                }
            )

    return pd.DataFrame(results)


def export_predictions_df(
    preds_df: pd.DataFrame,
    output_path: Path | str,
    fmt: str = "csv",
) -> Path:
    """Export predictions DataFrame to CSV or JSON and return the resolved output path."""
    fmt_clean = fmt.strip().lower()
    if fmt_clean not in {"csv", "json"}:
        raise ValueError("`fmt` must be either 'csv' or 'json'.")

    out_path = Path(resolve_output(output_path)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if fmt_clean == "csv":
        preds_df.to_csv(out_path, index=False)
    else:
        preds_df.to_json(out_path, orient="records", indent=2)

    print(f"Exported {len(preds_df)} predictions to {out_path}")
    return out_path


if __name__ == "__main__":
    bundle_file = Path(resolve_output(MODEL_REL_PATH))
    target_dir = Path(resolve_input(f"{DATA_DIR}/unprocessed"))

    preds_df = predict_directory_thresholds(
        recordings_dir=target_dir,
        bundle_path=bundle_file,
        is_cropped=False,
        safety_margin=0.05,
    )
    print(preds_df.head())

    # Export to CSV
    export_predictions_df(
        preds_df,
        output_path=f"{DATA_DIR}/predicted_thresholds.csv",
        fmt="csv",
    )

    # Or export to JSON (list of row objects)
    export_predictions_df(
        preds_df,
        output_path=f"{DATA_DIR}/predicted_thresholds.json",
        fmt="json",
    )
    bundle_file = Path(resolve_output(MODEL_REL_PATH))
    target_dir = Path(resolve_input(f"{DATA_DIR}/unprocessed"))

    preds_df = predict_directory_thresholds(
        recordings_dir=target_dir,
        bundle_path=bundle_file,
        is_cropped=False,
        safety_margin=0.05,
    )
    print(preds_df.head())