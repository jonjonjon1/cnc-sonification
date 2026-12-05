from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

from cnc_sonify.loader import (
    ParquetReadError,
    ParquetSource,
    Recording,
    SchemaError,
    default_channels,
)
from cnc_sonify.paths import resolve_input, resolve_output


DATA_DIR = Path("data/ideko")
INPUT = "unprocessed"
OUTPUT = "processed"
PER_SECOND = 10


@dataclass(frozen=True)
class AnalysisSettings:
    measure: str
    sample_rate: float
    fft_win: int
    fft_step: int
    axes: list[int]
    min_periods: int
    endpoint_rule: str


@dataclass(frozen=True)
class FileThreshold:
    threshold: float


def _fmt_vars(variables: dict, limit: int = 6) -> str:
    if not variables:
        return "-"
    return ", ".join(f"{k}={v}" for k, v in list(variables.items())[:limit])


def _resolve_channel(rec: Recording, name: str, role: str) -> str:
    if name not in rec.channels:
        raise ValueError(
            f"{role} channel '{name}' is not in this recording. "
            f"Available channels: {list(rec.channels)}"
        )
    return name


def _draw_spectrogram(
    ax: plt.Axes,
    audio: np.ndarray,
    sr: int,
    y_max: int = 12000,
    title: str | None = None,
) -> None:
    audio = np.asarray(audio, dtype=np.float64)
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    if len(mono) >= 2:
        nperseg = min(2048, len(mono))
        noverlap = min(1536, max(0, nperseg - 1))
        f, tt, sxx = spectrogram(mono, fs=sr, nperseg=nperseg, noverlap=noverlap)
        ax.pcolormesh(
            tt, f, 10 * np.log10(sxx + 1e-12), shading="auto",
            cmap="magma", vmin=-110, vmax=-30,
        )
    else:
        ax.text(
            0.5, 0.5, f"Too few samples for spectrogram ({len(mono)} sample(s))",
            ha="center", va="center", transform=ax.transAxes,
        )
    if title:
        ax.set_title(title)
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, min(y_max, sr / 2))
    ax.tick_params(labelsize=6)


def normalize_type_name(name: str) -> str:
    return name.replace("_", "").strip().lower()


def parse_threshold_key(key: str) -> tuple[str, int]:
    stem = key.removesuffix(".json")
    if "/" not in stem:
        raise ValueError(f"Expected '<type>/<index>.json' key, got: {key!r}")
    type_name, idx_str = stem.rsplit("/", 1)
    return type_name, int(idx_str)


def load_config(
    data_dir: Path,
) -> tuple[AnalysisSettings, dict[str, dict[int, FileThreshold]]]:
    json_path = next(Path(resolve_input(data_dir)).glob("*xy.json"))
    json_df = pd.read_json(json_path)
    json_clean = json_df.drop(columns=["format", "data_dir"])
    settings_series = json_clean["settings"].dropna()
    settings = AnalysisSettings(**dict(zip(settings_series.index, settings_series.values)))
    thresholds_series = json_clean["file_thresholds"].dropna()
    file_thresholds: dict[str, dict[int, FileThreshold]] = {}
    for raw_key, payload in thresholds_series.items():
        type_name, row_idx = parse_threshold_key(str(raw_key))
        norm_type = normalize_type_name(type_name)
        file_thresholds.setdefault(norm_type, {})[row_idx] = FileThreshold(
            threshold=float(payload["threshold"])
        )
    return settings, file_thresholds


def iter_recording_indices(src: ParquetSource):
    """Yield public loader recording indices; never inspect loader internals."""
    for recording_index in range(src.n_recordings):
        yield recording_index


def _concat_slices(values: object, starts: np.ndarray, ends: np.ndarray) -> list | np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 0:
        return values
    if len(starts) == 0:
        empty = np.empty((0, *arr.shape[1:]), dtype=arr.dtype)
        return empty.tolist() if isinstance(values, list) else empty
    combined = np.concatenate(
        [arr[int(start):int(end)] for start, end in zip(starts, ends)], axis=0
    )
    return combined.tolist() if isinstance(values, list) else combined


def build_single_row_for_entry(
    orig_row: dict,
    edges: np.ndarray,
    x_col: str,
    y_col: str,
    seg_idx: int,
    row_idx: int,
    n_samples: int,
    slice_other_arrays: bool = True,
) -> dict:
    starts, ends = edges[0::2], edges[1::2]
    row_copy = dict(orig_row)
    row_copy[x_col] = _concat_slices(orig_row[x_col], starts, ends)
    row_copy[y_col] = _concat_slices(orig_row[y_col], starts, ends)
    if slice_other_arrays:
        for col, value in orig_row.items():
            if col in (x_col, y_col):
                continue
            arr = np.asarray(value)
            if arr.ndim >= 1 and len(arr) == n_samples:
                row_copy[col] = _concat_slices(value, starts, ends)
    row_copy.update({
        "source_seg_idx": int(seg_idx),
        "source_row_idx": int(row_idx),
        "n_active_segments": int(len(starts)),
        "first_start_idx": int(starts[0]) if len(starts) else -1,
        "last_end_idx": int(ends[-1]) if len(ends) else -1,
    })
    return row_copy


def _normalize_for_hash(value: object) -> object:
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(item) for item in value]
    arr = np.asarray(value)
    if arr.ndim == 0:
        scalar = arr.item()
        if isinstance(scalar, float) and np.isnan(scalar):
            return "__NaN__"
        return scalar
    return [_normalize_for_hash(item) for item in arr.tolist()]


def _identical_row_signature(row: dict, ignore_keys: set[str] | None = None) -> str:
    skip = ignore_keys if ignore_keys is not None else {"source_seg_idx", "source_row_idx"}
    canonical = {
        key: _normalize_for_hash(value)
        for key, value in sorted(row.items())
        if key not in skip and not key.startswith("_")
    }
    encoded = json.dumps(canonical, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def deduplicate_identical_rows(
    rows: list[dict], ignore_keys: set[str] | None = None
) -> tuple[list[dict], int]:
    seen: set[str] = set()
    unique_rows: list[dict] = []
    removed = 0
    for row in rows:
        signature = _identical_row_signature(row, ignore_keys)
        if signature in seen:
            removed += 1
        else:
            seen.add(signature)
            unique_rows.append(row)
    return unique_rows, removed


def plot_audio(audio: np.ndarray, sr: int, y_max: int = 12000) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    _draw_spectrogram(ax, audio, sr, y_max=y_max)
    fig.tight_layout()
    return fig


def plot_original_and_cut(
    original: np.ndarray,
    cut_segments: list[np.ndarray],
    sr: int,
    y_max: int = 12000,
    layout: str = "vertical",
) -> plt.Figure:
    cut_audio = (
        np.vstack(cut_segments) if cut_segments
        else np.empty((0, original.shape[1] if original.ndim == 2 else 1))
    )
    if layout == "horizontal":
        fig, (ax_orig, ax_cut) = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
        ax_cut.set_ylabel("")
    else:
        fig, (ax_orig, ax_cut) = plt.subplots(2, 1, figsize=(10, 10))
    _draw_spectrogram(ax_orig, original, sr, y_max, "Original")
    _draw_spectrogram(
        ax_cut, cut_audio, sr, y_max,
        f"Cut ({len(cut_segments)} segment(s), {len(cut_audio) / sr:.2f}s total)",
    )
    fig.tight_layout()
    return fig


def _load_settings(path: Path) -> AnalysisSettings:
    frame = pd.read_json(path)
    if frame.empty:
        raise ValueError(f"Settings file is empty: {path}")
    row = frame.iloc[0]
    values = {column: row[column] for column in frame.columns}
    if "axes" in frame.columns:
        values["axes"] = frame["axes"].tolist()
    return AnalysisSettings(**values)


def _load_thresholds(path: Path) -> dict[str, dict[int, FileThreshold]]:
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    thresholds: dict[str, dict[int, FileThreshold]] = {}
    for stem, entries in raw.items():
        thresholds[stem] = {
            int(index): FileThreshold(float(value["threshold"] if isinstance(value, dict) else value))
            for index, value in entries.items()
        }
    return thresholds


def preprocess_directory(
    input_dir: Path,
    output_dir: Path,
    settings: AnalysisSettings,
    file_thresholds: dict[str, dict[int, FileThreshold]],
    debug: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for src_path in sorted(input_dir.glob("*.parquet")):
        path = Path(resolve_input(src_path))
        try:
            src = ParquetSource(path)
        except (ParquetReadError, SchemaError, FileNotFoundError) as exc:
            print(f"[skip] {exc.summary() if isinstance(exc, ParquetReadError) else exc}")
            if debug and isinstance(exc, ParquetReadError):
                print(exc.traceback_text)
            elif debug:
                traceback.print_exc()
            continue

        if src.layout != "row":
            print(f"[skip] {path.name}: expected one-recording-per-row parquet, got layout={src.layout!r}")
            continue

        raw_df = pd.read_parquet(path)
        type_thresholds = file_thresholds.get(path.stem, {})
        cropped_rows: list[dict] = []
        print(path.name)
        print(f"  {src.describe()}")

        for row_idx in iter_recording_indices(src):
            threshold_obj = type_thresholds.get(row_idx)
            if threshold_obj is None:
                print(f"  [skip] row {row_idx}: no threshold configured")
                continue
            if row_idx >= len(raw_df):
                print(f"  [skip] row {row_idx}: outside dataframe with {len(raw_df)} rows")
                continue
            try:
                rec = src.load(row_idx)
                orig_row = raw_df.iloc[row_idx].to_dict()
                accel_channels = [name for name in rec.channels if "acel" in name.lower()]
                x_col, y_col = default_channels(accel_channels)
                _resolve_channel(rec, x_col, "x axis")
                _resolve_channel(rec, y_col, "y axis")
            except (IndexError, SchemaError, ValueError) as exc:
                print(f"  [skip] row {row_idx}: {exc}")
                if debug:
                    traceback.print_exc()
                continue

            row_sr = float(rec.fs or settings.sample_rate)
            x_axis = np.asarray(rec.channels[x_col], dtype=np.float64)
            y_axis = np.asarray(rec.channels[y_col], dtype=np.float64)
            n = min(len(x_axis), len(y_axis))
            if n == 0:
                print(f"  [skip] row {row_idx}: selected channels contain no samples")
                continue

            data = np.column_stack((x_axis[:n], y_axis[:n]))
            win_samples = max(1, int(round(row_sr / PER_SECOND)))
            magnitude = np.hypot(data[:, 0], data[:, 1])
            rolling_mean = (
                pd.Series(magnitude)
                .rolling(window=win_samples, min_periods=win_samples)
                .mean()
                .to_numpy()
            )
            active = np.nan_to_num(
                rolling_mean >= threshold_obj.threshold, nan=False
            ).astype(bool)
            padded = np.concatenate(([False], active, [False]))
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            cropped_rows.append(build_single_row_for_entry(
                orig_row=orig_row,
                edges=edges,
                x_col=x_col,
                y_col=y_col,
                seg_idx=row_idx,
                row_idx=row_idx,
                n_samples=n,
            ))
            if debug:
                segments = [data[a:b] for a, b in zip(edges[0::2], edges[1::2])]
                fig = plot_original_and_cut(data, segments, sr=max(1, int(round(row_sr))))
                debug_dir = Path("test_graphs") / path.stem
                debug_dir.mkdir(exist_ok=True, parents=True)
                fig.savefig(debug_dir / f"{path.stem}_row{row_idx}.png")
                plt.close(fig)

        if cropped_rows:
            unique_rows, removed = deduplicate_identical_rows(
                cropped_rows, ignore_keys={"source_seg_idx"}
            )
            out_path = output_dir / f"{path.stem}_cropped.parquet"
            pd.DataFrame(unique_rows).to_parquet(out_path, index=False)
            print(
                f"  saved {len(unique_rows)} row(s), removed {removed} duplicate(s) "
                f"-> {out_path}"
            )
        else:
            print(f"  [skip save] no rows with configured thresholds for {path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop IDEKO parquet recordings using per-recording RMS thresholds."
    )
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / INPUT)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / OUTPUT)
    parser.add_argument("--settings", type=Path, default=DATA_DIR / "settings.json")
    parser.add_argument("--thresholds", type=Path, default=DATA_DIR / "thresholds.json")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    input_dir = Path(resolve_input(args.input_dir))
    output_dir = Path(resolve_output(args.output_dir))
    settings_path = Path(resolve_input(args.settings))
    thresholds_path = Path(resolve_input(args.thresholds))
    settings = _load_settings(settings_path)
    thresholds = _load_thresholds(thresholds_path)
    preprocess_directory(input_dir, output_dir, settings, thresholds, debug=args.debug)


if __name__ == "__main__":
    main()
