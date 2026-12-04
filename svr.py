import json
from pathlib import Path
import traceback
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from cnc_sonify.loader import (
    ParquetReadError,
    ParquetSource,
    SchemaError,
    default_channels,
)
from cnc_sonify.paths import resolve_input, resolve_output
from preprocess import (
    AnalysisSettings,
    FileThreshold,
    _fmt_vars,
    _resolve_channel,
    iter_segment_rows,
)

DATA_DIR = "data/ideko"
UNPROCESSED = "unprocessed"
PROCESSED = "processed"
MODEL_REL_PATH = f"{DATA_DIR}/svr_threshold_model.joblib"
DEBUG = False
PER_SECOND = 10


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


def _normalize_file_thresholds(file_thresholds: dict) -> dict[str, dict[int, float]]:
    """Convert dict[str, dict[int, FileThreshold]] into clean finite float lookups."""
    normalized: dict[str, dict[int, float]] = {}
    if not isinstance(file_thresholds, dict):
        return normalized

    for file_stem, inner in file_thresholds.items():
        if not isinstance(inner, dict):
            continue
        clean_inner: dict[int, float] = {}
        for idx_key, entry in inner.items():
            try:
                int_idx = int(idx_key)
            except (TypeError, ValueError):
                continue

            raw_val = getattr(entry, "threshold", entry)
            if raw_val is None or isinstance(raw_val, bool):
                continue
            try:
                val = float(raw_val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                clean_inner[int_idx] = val

        normalized[str(file_stem)] = clean_inner

    return normalized


def _load_recordings_from_dir(
    recordings_dir: Path,
    clean_thresholds: dict[str, dict[int, float]],
    settings: AnalysisSettings,
    win_sec: float,
    is_cropped: bool,
) -> tuple[list[dict], list[float], list[str], list[str]]:
    """
    Load either uncropped or pre-cropped parquet recordings using the exact same
    ParquetSource / iter_segment_rows pipeline.
    """
    rows: list[dict] = []
    targets: list[float] = []
    conditions: list[str] = []
    groups: list[str] = []

    recordings_dir = Path(recordings_dir)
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

        print(f"{path.name}")
        print(f"  {src.describe()}")

        raw_df = pd.read_parquet(path)
        type_thresholds = clean_thresholds.get(path.stem, {})

        for seg_idx, row_idx in iter_segment_rows(src._segments):
            try:
                rec = src.load(row_idx)
            except (IndexError, SchemaError) as exc:
                print(f"  [skip] seg {seg_idx}, row {row_idx}: {exc}")
                continue

            status = rec.status
            print(
                f"  using seg {seg_idx}, row {row_idx} of {src.n_recordings - 1} "
                f"(recording {row_idx + 1} of {src.n_recordings}) · tool={status}"
                + (f" (break={rec.defective_raw!r})" if status == "unknown" else "")
            )
            print(f"  cutting variables: {_fmt_vars(rec.variables)}")

            orig_row = raw_df.iloc[row_idx].to_dict()
            row_sr = float(orig_row.get("sample_freq") or settings.sample_rate)

            accel_channels = [name for name in rec.channels if "acel" in name.lower()]
            x_col, y_col = default_channels(accel_channels)
            _resolve_channel(rec, x_col, "x axis")
            _resolve_channel(rec, y_col, "y axis")

            x_axis = np.asarray(rec.channels[x_col], dtype=np.float64)
            y_axis = np.asarray(rec.channels[y_col], dtype=np.float64)
            n = min(len(x_axis), len(y_axis))
            if n == 0:
                print(
                    f"  [skip] seg {seg_idx}, row {row_idx}: selected channels hold no samples"
                )
                continue

            data = np.column_stack([x_axis[:n], y_axis[:n]]).astype(np.float64)

            thresh_val = type_thresholds.get(int(row_idx))
            if thresh_val is None:
                continue

            target = thresh_val
            if is_cropped:
                min_r_rms = min_rolling_mean_rms(data, fs=row_sr, win_sec=win_sec)
                target = max(0.0, min(target, float(min_r_rms) * 0.90))

            base_cond = str(orig_row.get("condition") or path.stem)
            group_id = str(
                orig_row.get("recording_id") or f"{path.stem}:seg{seg_idx}:row{row_idx}"
            )

            feats = extract_features(data, fs=row_sr, win_sec=win_sec)
            feats["is_cropped"] = 1.0 if is_cropped else 0.0
            feats["sample_rate"] = row_sr
            feats["duration_sec"] = float(len(data) / row_sr) if row_sr > 0 else 0.0

            rows.append(feats)
            targets.append(target)
            conditions.append(f"{base_cond}_{'cropped' if is_cropped else 'uncropped'}")
            groups.append(group_id)

    return rows, targets, conditions, groups


def build_combined_dataset(
    unprocessed_dir: Path,
    cropped_dir: Path | None,
    file_thresholds: dict,
    settings: AnalysisSettings,
    win_sec: float = 0.5,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    clean_thresholds = _normalize_file_thresholds(file_thresholds)

    u_rows, u_y, u_cond, u_grp = _load_recordings_from_dir(
        unprocessed_dir, clean_thresholds, settings, win_sec=win_sec, is_cropped=False
    )

    all_rows = list(u_rows)
    all_y = list(u_y)
    all_cond = list(u_cond)
    all_grp = list(u_grp)

    if cropped_dir is not None:
        c_rows, c_y, c_cond, c_grp = _load_recordings_from_dir(
            cropped_dir, clean_thresholds, settings, win_sec=win_sec, is_cropped=True
        )
        all_rows.extend(c_rows)
        all_y.extend(c_y)
        all_cond.extend(c_cond)
        all_grp.extend(c_grp)

    return (
        pd.DataFrame(all_rows),
        np.array(all_y, dtype=np.float64),
        np.array(all_cond),
        np.array(all_grp),
    )


def split_train_val_test_grouped_stratified(
    X: pd.DataFrame,
    y: np.ndarray,
    conditions: np.ndarray,
    groups: np.ndarray,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    random_state: int = 42,
):
    """
    Create disjoint train, validation, and test splits using StratifiedGroupKFold
    so groups never leak across splits while condition counts stay balanced.
    """
    if not (0.0 < test_fraction < 1.0) or not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction and test_fraction must be between 0 and 1.")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be less than 1.0.")

    test_splits = max(2, int(round(1.0 / test_fraction)))
    sgkf_test = StratifiedGroupKFold(
        n_splits=test_splits, shuffle=True, random_state=random_state
    )
    trainval_idx, test_idx = next(sgkf_test.split(X, conditions, groups))

    X_tv = X.iloc[trainval_idx].reset_index(drop=True)
    cond_tv = conditions[trainval_idx]
    grp_tv = groups[trainval_idx]

    val_share_of_tv = val_fraction / (1.0 - test_fraction)
    val_splits = max(2, int(round(1.0 / val_share_of_tv)))
    sgkf_val = StratifiedGroupKFold(
        n_splits=val_splits, shuffle=True, random_state=random_state + 1
    )
    rel_train_idx, rel_val_idx = next(sgkf_val.split(X_tv, cond_tv, grp_tv))

    train_idx = trainval_idx[rel_train_idx]
    val_idx = trainval_idx[rel_val_idx]

    return {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "X_val": X.iloc[val_idx].reset_index(drop=True),
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_train": y[train_idx],
        "y_val": y[val_idx],
        "y_test": y[test_idx],
        "cond_train": conditions[train_idx],
        "cond_val": conditions[val_idx],
        "cond_test": conditions[test_idx],
        "grp_train": groups[train_idx],
        "grp_val": groups[val_idx],
        "grp_test": groups[test_idx],
    }


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.isclose(np.var(y_true), 0.0):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _print_cropped_breakdown(
    split_name: str, X_split: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
):
    cropped_col = X_split["is_cropped"].to_numpy()
    for flag, label in [
        (False, "is_cropped=False (uncropped)"),
        (True, "is_cropped=True (cropped)"),
    ]:
        target_val = 1.0 if flag else 0.0
        mask = np.isclose(cropped_col, target_val)
        count = int(np.sum(mask))
        if count == 0:
            print(f"  [{split_name}] {label}: n=0")
            continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        r2 = _safe_r2(y_true[mask], y_pred[mask])
        print(f"  [{split_name}] {label}: n={count} | MAE={mae:.4f} | R2={r2:.4f}")


def _build_svr_pipeline(params: dict):
    return make_pipeline(
        StandardScaler(),
        SVR(
            kernel="rbf",
            C=params["C"],
            epsilon=params["epsilon"],
            gamma=params["gamma"],
        ),
    )

def tune_svr_on_val(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
):
    """Search C, epsilon, and gamma by fitting on X_train and scoring MAE on X_val."""
    param_grid = {
        "C": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
        "epsilon": [0.01, 0.05, 0.1, 0.25, 0.5],
        "gamma": ["scale", "auto", 0.005, 0.01, 0.05, 0.1],
    }

    best_mae = float("inf")
    best_params: dict | None = None
    best_val_model = None

    for c_val in param_grid["C"]:
        for eps_val in param_grid["epsilon"]:
            for gamma_val in param_grid["gamma"]:
                params = {"C": c_val, "epsilon": eps_val, "gamma": gamma_val}
                pipe = _build_svr_pipeline(params)
                pipe.fit(X_train, y_train)
                val_pred = np.maximum(0.0, pipe.predict(X_val))
                val_mae = float(mean_absolute_error(y_val, val_pred))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_params = params
                    best_val_model = pipe

    print(f"Best SVR params on X_val: {best_params} (Val MAE={best_mae:.4f})")
    return best_val_model, best_params


def evaluate_with_baselines_and_cropped_comparison(splits: dict):
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    print(
        f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}"
    )
    print(
        "Cropped counts -> "
        f"train: {int(np.sum(np.isclose(X_train['is_cropped'], 1.0)))}, "
        f"val: {int(np.sum(np.isclose(X_val['is_cropped'], 1.0)))}, "
        f"test: {int(np.sum(np.isclose(X_test['is_cropped'], 1.0)))}"
    )

    mean_pred = float(np.mean(y_train))
    median_pred = float(np.median(y_train))

    for baseline_name, const_val in [
        ("Naive Mean", mean_pred),
        ("Naive Median", median_pred),
    ]:
        val_base = np.full_like(y_val, const_val, dtype=np.float64)
        test_base = np.full_like(y_test, const_val, dtype=np.float64)
        print(
            f"{baseline_name} ({const_val:.4f}) -> "
            f"Val MAE={mean_absolute_error(y_val, val_base):.4f} (R2={_safe_r2(y_val, val_base):.4f}) | "
            f"Test MAE={mean_absolute_error(y_test, test_base):.4f} (R2={_safe_r2(y_test, test_base):.4f})"
        )

    val_model, best_params = tune_svr_on_val(X_train, y_train, X_val, y_val)
    val_preds = np.maximum(0.0, val_model.predict(X_val))

    print(
        f"Train-only SVR on Val -> "
        f"Val MAE={mean_absolute_error(y_val, val_preds):.4f} | "
        f"Val R2={_safe_r2(y_val, val_preds):.4f}"
    )

    X_train_val = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_train_val = np.concatenate([y_train, y_val], axis=0)
    final_model = _build_svr_pipeline(best_params)
    final_model.fit(X_train_val, y_train_val)

    test_preds = np.maximum(0.0, final_model.predict(X_test))
    print(
        f"Refitted (train+val) SVR on Test -> "
        f"Test MAE={mean_absolute_error(y_test, test_preds):.4f} | "
        f"Test R2={_safe_r2(y_test, test_preds):.4f}"
    )

    print("\nBreakdown by is_cropped:")
    _print_cropped_breakdown("val (train-fit)", X_val, y_val, val_preds)
    _print_cropped_breakdown("test (train+val-fit)", X_test, y_test, test_preds)

    return final_model, best_params, val_preds, test_preds


if __name__ == "__main__":
    unprocessed_dir = Path(resolve_input(f"{DATA_DIR}/{UNPROCESSED}"))
    processed_dir = Path(resolve_output(f"{DATA_DIR}/{PROCESSED}"))

    settings_path = Path(resolve_input(f"{DATA_DIR}/settings.json"))
    settings_df = pd.read_json(settings_path)
    settings_row0 = settings_df.iloc[0]
    to_native = lambda val: int(val) if isinstance(val, np.integer) else val
    settings_kwargs = {c: to_native(settings_row0[c]) for c in settings_df.columns}
    if "axes" in settings_df.columns:
        settings_kwargs["axes"] = settings_df["axes"].tolist()

    settings = AnalysisSettings(**settings_kwargs)

    thresholds_path = Path(resolve_input(f"{DATA_DIR}/thresholds.json"))
    with open(thresholds_path, "r", encoding="utf-8") as json_input:
        thresholds_dict = json.load(json_input)

    file_thresholds: dict[str, dict[int, FileThreshold]] = {}
    for key, value in thresholds_dict.items():
        inner_temp: dict[int, FileThreshold] = {}
        for inner_key, inner_value in value.items():
            inner_temp[int(inner_key)] = FileThreshold(inner_value)
        file_thresholds[key] = inner_temp

    X, y, conditions, groups = build_combined_dataset(
        unprocessed_dir,
        processed_dir,
        file_thresholds,
        settings,
        win_sec=1.0 / PER_SECOND,
    )
    print(f"Loaded {len(X)} samples with {X.shape[1] if len(X) else 0} features.")

    if len(X) > 0:
        splits = split_train_val_test_grouped_stratified(
            X,
            y,
            conditions,
            groups,
            val_fraction=0.15,
            test_fraction=0.20,
            random_state=42,
        )
        final_model, best_params, _, _ = evaluate_with_baselines_and_cropped_comparison(
            splits
        )

        model_path = Path(resolve_output(MODEL_REL_PATH)).resolve()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": final_model,
            "best_params": best_params,
            "win_sec": 1.0 / PER_SECOND,
            "default_sample_rate": float(settings.sample_rate),
            "feature_names": list(
                getattr(final_model, "feature_names_in_", splits["X_train"].columns)
            ),
        }
        joblib.dump(bundle, model_path)
        print(f"Saved model bundle to {model_path}")