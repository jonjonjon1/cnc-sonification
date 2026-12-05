from __future__ import annotations

import argparse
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

from cnc_sonify.loader import ParquetReadError, ParquetSource, SchemaError, default_channels
from cnc_sonify.paths import resolve_input, resolve_output
from preprocess import AnalysisSettings


DATA_DIR = Path("data/ideko")
UNPROCESSED = "unprocessed"
PROCESSED = "processed"
MODEL_REL_PATH = DATA_DIR / "svr_threshold_model.joblib"
PER_SECOND = 10


def _rolling_rms_1d(signal: np.ndarray, window: int) -> np.ndarray:
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return np.array([], dtype=np.float64)
    if window <= 1:
        return np.abs(sig)
    if sig.size < window:
        return np.array([np.sqrt(np.mean(sig ** 2))])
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


def _normalize_file_thresholds(file_thresholds: dict) -> dict[str, dict[int, float]]:
    normalized: dict[str, dict[int, float]] = {}
    if not isinstance(file_thresholds, dict):
        return normalized
    for stem, entries in file_thresholds.items():
        if not isinstance(entries, dict):
            continue
        cleaned: dict[int, float] = {}
        for index, entry in entries.items():
            try:
                idx = int(index)
                value = entry.get("threshold") if isinstance(entry, dict) else getattr(entry, "threshold", entry)
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                cleaned[idx] = number
        normalized[str(stem)] = cleaned
    return normalized


def _load_recordings_from_dir(
    recordings_dir: Path,
    clean_thresholds: dict[str, dict[int, float]],
    settings: AnalysisSettings,
    win_sec: float,
    is_cropped: bool,
    debug: bool = False,
) -> tuple[list[dict], list[float], list[str], list[str]]:
    features_out: list[dict] = []
    targets: list[float] = []
    conditions: list[str] = []
    groups: list[str] = []

    for parquet_path in sorted(Path(recordings_dir).glob("*.parquet")):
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

        original_stem = path.stem.removesuffix("_cropped")
        threshold_by_row = clean_thresholds.get(original_stem, {})
        raw_df = pd.read_parquet(path)
        print(f"{path.name}: {src.describe()}")

        for recording_index in range(src.n_recordings):
            try:
                rec = src.load(recording_index)
                if recording_index >= len(raw_df):
                    raise IndexError("recording index is outside the parquet DataFrame")
                source_row = raw_df.iloc[recording_index].to_dict()
                original_row_idx = int(source_row.get("source_row_idx", recording_index))
                threshold = threshold_by_row.get(original_row_idx)
                if threshold is None:
                    if debug:
                        print(f"  [skip] row {recording_index}: no threshold for original row {original_row_idx}")
                    continue

                accel = [name for name in rec.channels if "acel" in name.lower()]
                x_name, y_name = default_channels(accel)
                x = np.asarray(rec.channels[x_name], dtype=np.float64)
                y = np.asarray(rec.channels[y_name], dtype=np.float64)
                n = min(len(x), len(y))
                if n == 0:
                    print(f"  [skip] row {recording_index}: empty selected channels")
                    continue
                data = np.column_stack((x[:n], y[:n]))
                fs = float(rec.fs or settings.sample_rate)
                target = float(threshold)
                if is_cropped:
                    target = max(0.0, min(target, min_rolling_mean_rms(data, fs, win_sec) * 0.90))

                condition = str(source_row.get("condition") or original_stem)
                # Original and cropped variants must share a group to prevent leakage.
                group_id = f"{original_stem}:row{original_row_idx}"
                features = extract_features(data, fs, win_sec)
                features.update({
                    "is_cropped": 1.0 if is_cropped else 0.0,
                    "sample_rate": fs,
                    "duration_sec": float(n / fs) if fs > 0 else 0.0,
                })
            except (IndexError, SchemaError, ValueError, KeyError) as exc:
                print(f"  [skip] row {recording_index}: {exc}")
                if debug:
                    traceback.print_exc()
                continue

            features_out.append(features)
            targets.append(target)
            conditions.append(f"{condition}_{'cropped' if is_cropped else 'uncropped'}")
            groups.append(group_id)

    return features_out, targets, conditions, groups


def build_combined_dataset(
    unprocessed_dir: Path,
    cropped_dir: Path | None,
    file_thresholds: dict,
    settings: AnalysisSettings,
    win_sec: float = 0.5,
    debug: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    clean = _normalize_file_thresholds(file_thresholds)
    all_features, all_targets, all_conditions, all_groups = _load_recordings_from_dir(
        unprocessed_dir, clean, settings, win_sec, is_cropped=False, debug=debug
    )
    if cropped_dir is not None:
        cropped = _load_recordings_from_dir(
            cropped_dir, clean, settings, win_sec, is_cropped=True, debug=debug
        )
        for destination, source in zip(
            (all_features, all_targets, all_conditions, all_groups), cropped
        ):
            destination.extend(source)
    return (
        pd.DataFrame(all_features),
        np.asarray(all_targets, dtype=np.float64),
        np.asarray(all_conditions),
        np.asarray(all_groups),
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
    if not (0 < test_fraction < 1 and 0 < val_fraction < 1):
        raise ValueError("val_fraction and test_fraction must be between 0 and 1.")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be less than 1.")
    test_splits = max(2, int(round(1 / test_fraction)))
    sgkf_test = StratifiedGroupKFold(n_splits=test_splits, shuffle=True, random_state=random_state)
    train_val_idx, test_idx = next(sgkf_test.split(X, conditions, groups))
    X_tv = X.iloc[train_val_idx].reset_index(drop=True)
    cond_tv, grp_tv = conditions[train_val_idx], groups[train_val_idx]
    val_share = val_fraction / (1 - test_fraction)
    val_splits = max(2, int(round(1 / val_share)))
    sgkf_val = StratifiedGroupKFold(n_splits=val_splits, shuffle=True, random_state=random_state + 1)
    rel_train, rel_val = next(sgkf_val.split(X_tv, cond_tv, grp_tv))
    train_idx, val_idx = train_val_idx[rel_train], train_val_idx[rel_val]
    return {
        "X_train": X.iloc[train_idx].reset_index(drop=True),
        "X_val": X.iloc[val_idx].reset_index(drop=True),
        "X_test": X.iloc[test_idx].reset_index(drop=True),
        "y_train": y[train_idx], "y_val": y[val_idx], "y_test": y[test_idx],
        "cond_train": conditions[train_idx], "cond_val": conditions[val_idx],
        "cond_test": conditions[test_idx],
        "grp_train": groups[train_idx], "grp_val": groups[val_idx],
        "grp_test": groups[test_idx],
    }


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2 or np.isclose(np.var(y_true), 0.0):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _build_svr_pipeline(params: dict):
    return make_pipeline(
        StandardScaler(),
        SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"], gamma=params["gamma"]),
    )


def tune_svr_on_val(X_train, y_train, X_val, y_val):
    param_grid = {
        "C": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
        "epsilon": [0.01, 0.05, 0.1, 0.25, 0.5],
        "gamma": ["scale", "auto", 0.005, 0.01, 0.05, 0.1],
    }
    best_mae, best_params, best_model = float("inf"), None, None
    for c in param_grid["C"]:
        for epsilon in param_grid["epsilon"]:
            for gamma in param_grid["gamma"]:
                params = {"C": c, "epsilon": epsilon, "gamma": gamma}
                model = _build_svr_pipeline(params)
                model.fit(X_train, y_train)
                prediction = np.maximum(0.0, model.predict(X_val))
                mae = float(mean_absolute_error(y_val, prediction))
                if mae < best_mae:
                    best_mae, best_params, best_model = mae, params, model
    if best_model is None:
        raise RuntimeError("SVR tuning did not produce a fitted model.")
    print(f"Best SVR params on validation set: {best_params} (MAE={best_mae:.4f})")
    return best_model, best_params


def _print_cropped_breakdown(split_name, X_split, y_true, y_pred):
    cropped = X_split["is_cropped"].to_numpy()
    for flag, label in [(False, "uncropped"), (True, "cropped")]:
        mask = np.isclose(cropped, float(flag))
        if not np.any(mask):
            print(f"  [{split_name}] {label}: n=0")
            continue
        mae = mean_absolute_error(y_true[mask], y_pred[mask])
        print(f"  [{split_name}] {label}: n={int(mask.sum())} | MAE={mae:.4f} | R2={_safe_r2(y_true[mask], y_pred[mask]):.4f}")


def evaluate_with_baselines_and_cropped_comparison(splits: dict):
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    print(f"Split sizes -> train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
    print(
        "Cropped counts -> "
        f"train: {int(np.sum(X_train['is_cropped'] == 1))}, "
        f"val: {int(np.sum(X_val['is_cropped'] == 1))}, "
        f"test: {int(np.sum(X_test['is_cropped'] == 1))}"
    )
    for name, constant in [
        ("Naive Mean", float(np.mean(y_train))),
        ("Naive Median", float(np.median(y_train))),
    ]:
        print(
            f"{name} ({constant:.4f}) -> "
            f"Val MAE={mean_absolute_error(y_val, np.full_like(y_val, constant)):.4f} "
            f"(R2={_safe_r2(y_val, np.full_like(y_val, constant)):.4f}) | "
            f"Test MAE={mean_absolute_error(y_test, np.full_like(y_test, constant)):.4f} "
            f"(R2={_safe_r2(y_test, np.full_like(y_test, constant)):.4f})"
        )

    val_model, best_params = tune_svr_on_val(X_train, y_train, X_val, y_val)
    val_pred = np.maximum(0.0, val_model.predict(X_val))
    print(
        f"Train-only SVR on validation -> MAE={mean_absolute_error(y_val, val_pred):.4f} "
        f"| R2={_safe_r2(y_val, val_pred):.4f}"
    )
    X_train_val = pd.concat([X_train, X_val], ignore_index=True)
    y_train_val = np.concatenate([y_train, y_val])
    final_model = _build_svr_pipeline(best_params)
    final_model.fit(X_train_val, y_train_val)
    test_pred = np.maximum(0.0, final_model.predict(X_test))
    print(
        f"Refitted SVR on test -> MAE={mean_absolute_error(y_test, test_pred):.4f} "
        f"| R2={_safe_r2(y_test, test_pred):.4f}"
    )
    print("\nBreakdown by crop status:")
    _print_cropped_breakdown("validation", X_val, y_val, val_pred)
    _print_cropped_breakdown("test", X_test, y_test, test_pred)
    return final_model, best_params, val_pred, test_pred


def _load_settings(path: Path) -> AnalysisSettings:
    frame = pd.read_json(path)
    if frame.empty:
        raise ValueError(f"Settings file is empty: {path}")
    row = frame.iloc[0]
    values = {column: row[column] for column in frame.columns}
    if "axes" in frame.columns:
        values["axes"] = frame["axes"].tolist()
    return AnalysisSettings(**values)


def _load_threshold_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an SVR threshold model on IDEKO recordings.")
    parser.add_argument("--unprocessed-dir", type=Path, default=DATA_DIR / UNPROCESSED)
    parser.add_argument("--processed-dir", type=Path, default=DATA_DIR / PROCESSED)
    parser.add_argument("--settings", type=Path, default=DATA_DIR / "settings.json")
    parser.add_argument("--thresholds", type=Path, default=DATA_DIR / "thresholds.json")
    parser.add_argument("--model-out", type=Path, default=MODEL_REL_PATH)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    settings = _load_settings(Path(resolve_input(args.settings)))
    thresholds = _load_threshold_json(Path(resolve_input(args.thresholds)))
    X, y, conditions, groups = build_combined_dataset(
        Path(resolve_input(args.unprocessed_dir)),
        Path(resolve_input(args.processed_dir)),
        thresholds,
        settings,
        win_sec=1.0 / PER_SECOND,
        debug=args.debug,
    )
    print(f"Loaded {len(X)} samples with {X.shape[1] if len(X) else 0} features.")
    if len(X) < 3:
        raise RuntimeError("Not enough usable recordings to train and evaluate the SVR.")
    if len(np.unique(groups)) < 3:
        raise RuntimeError("At least three distinct source recordings/groups are required for grouped splitting.")

    splits = split_train_val_test_grouped_stratified(
        X, y, conditions, groups, val_fraction=0.15, test_fraction=0.20, random_state=42
    )
    model, params, _, _ = evaluate_with_baselines_and_cropped_comparison(splits)
    model_path = Path(resolve_output(args.model_out)).resolve()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "best_params": params,
        "win_sec": 1.0 / PER_SECOND,
        "default_sample_rate": float(settings.sample_rate),
        "feature_names": list(X.columns),
    }
    joblib.dump(bundle, model_path)
    print(f"Saved model bundle to {model_path}")


if __name__ == "__main__":
    main()
