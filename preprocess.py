from dataclasses import dataclass
from pathlib import Path
import traceback
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram
import hashlib
import json

from cnc_sonify.loader import (
    ParquetReadError,
    ParquetSource,
    Recording,
    SchemaError,
    default_channels,
)
from cnc_sonify.paths import resolve_input, resolve_output

DATA_DIR = "data/ideko"
INPUT = "unprocessed"
OUTPUT = "processed"
DEBUG = False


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
    items = list(variables.items())[:limit]
    return ", ".join(f"{k}={v}" for k, v in items)


def _resolve_channel(rec: Recording, name: str, role: str) -> str:
    if name in rec.channels:
        return name
    raise ValueError(
        f"{role} channel '{name}' is not in this recording. "
        f"Available channels: {list(rec.channels)}"
    )


def _draw_spectrogram(
    ax: plt.Axes,
    audio: np.ndarray,
    sr: int,
    y_max: int = 12000,
    title: str | None = None,
) -> None:
    """Render a spectrogram of a 2D (N, channels) signal onto `ax`."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim == 1:
        mono = audio
    else:
        mono = audio.mean(axis=1)

    nperseg = min(2048, len(mono))
    noverlap = min(1536, nperseg // 2) if nperseg > 1 else 0

    if len(mono) >= 2 and nperseg >= 2:
        f, tt, sxx = spectrogram(mono, fs=sr, nperseg=nperseg, noverlap=noverlap)
        ax.pcolormesh(
            tt,
            f,
            10 * np.log10(sxx + 1e-12),
            shading="auto",
            cmap="magma",
            vmin=-110,
            vmax=-30,
        )
    else:
        ax.text(
            0.5,
            0.5,
            "Too few samples for spectrogram",
            ha="center",
            va="center",
            transform=ax.transAxes,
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
    """Parse 'type/index.json' (or 'type/index') into (type_name, row_index)."""
    stem = key.removesuffix(".json")
    if "/" not in stem:
        raise ValueError(f"Expected '<type>/<index>.json' key, got: {key!r}")
    type_name, idx_str = stem.rsplit("/", 1)
    return type_name, int(idx_str)


def load_config(
    data_dir: Path,
) -> tuple[AnalysisSettings, dict[str, dict[int, FileThreshold]]]:
    json_path = next(Path(resolve_input(data_dir)).glob("*.json"))
    json_df = pd.read_json(json_path)
    json_clean = json_df.drop(columns=["format", "data_dir"])

    settings_series = json_clean["settings"].dropna()
    settings = AnalysisSettings(
        **dict(zip(settings_series.index, settings_series.values))
    )

    thresholds_series = json_clean["file_thresholds"].dropna()
    file_thresholds: dict[str, dict[int, FileThreshold]] = {}
    for raw_key, payload in thresholds_series.items():
        type_name, row_idx = parse_threshold_key(str(raw_key))
        norm_type = normalize_type_name(type_name)
        file_thresholds.setdefault(norm_type, {})[row_idx] = FileThreshold(
            threshold=float(payload["threshold"])
        )

    return settings, file_thresholds


def iter_segment_rows(segments: list[tuple[int, int]]):
    """Yield (seg_idx, row_idx) across all row ranges in `src._segments`."""
    for seg_idx, (start, end) in enumerate(segments):
        for row_idx in range(start, end):
            yield seg_idx, row_idx


def slice_channel_values(values: object, start: int, end: int) -> list | np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 0:
        return values
    sliced = arr[start:end]
    return sliced.tolist() if isinstance(values, list) else sliced


def build_schema_matched_rows(
    orig_row: dict,
    edges: np.ndarray,
    x_col: str,
    y_col: str,
    seg_idx: int,
    row_idx: int,
    n_samples: int,
    slice_other_arrays: bool = False,
) -> list[dict]:
    """Return rows with original columns intact, replacing x_col and y_col with cropped slices."""
    starts = edges[0::2]
    ends = edges[1::2]
    out_rows: list[dict] = []

    for cut_idx, (start, end) in enumerate(zip(starts, ends)):
        s, e = int(start), int(end)
        row_copy = dict(orig_row)

        row_copy[x_col] = slice_channel_values(orig_row[x_col], s, e)
        row_copy[y_col] = slice_channel_values(orig_row[y_col], s, e)

        if slice_other_arrays:
            for col, val in orig_row.items():
                if col in (x_col, y_col):
                    continue
                arr = np.asarray(val)
                if arr.ndim >= 1 and len(arr) == n_samples:
                    row_copy[col] = slice_channel_values(val, s, e)

        row_copy["source_seg_idx"] = seg_idx
        row_copy["source_row_idx"] = row_idx
        row_copy["segment_idx"] = cut_idx
        row_copy["start_idx"] = s
        row_copy["end_idx"] = e
        out_rows.append(row_copy)

    return out_rows

def _normalize_for_hash(value: object) -> object:
    """Convert scalars, NumPy types/arrays, and lists into JSON-serializable values."""
    if isinstance(value, (list, tuple)):
        return [_normalize_for_hash(item) for item in value]
    arr = np.asarray(value)
    if arr.ndim == 0:
        scalar = arr.item()
        if isinstance(scalar, float) and np.isnan(scalar):
            return "__NaN__"
        return scalar
    return [_normalize_for_hash(item) for item in arr.tolist()]


def _identical_row_signature(
    row: dict,
    ignore_keys: set[str] | None = None,
) -> str:
    """Return a deterministic SHA-256 hash representing an entire row's data."""
    skip = ignore_keys or {"source_seg_idx", "source_row_idx", "segment_idx"}
    canonical = {
        k: _normalize_for_hash(v)
        for k, v in sorted(row.items())
        if k not in skip and not k.startswith("_")
    }
    encoded = json.dumps(canonical, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def deduplicate_identical_rows(
    rows: list[dict],
    ignore_keys: set[str] | None = None,
) -> tuple[list[dict], int]:
    """Remove exact duplicate cropped rows while preserving first-seen order."""
    seen: set[str] = set()
    unique_rows: list[dict] = []
    removed = 0

    for row in rows:
        sig = _identical_row_signature(row, ignore_keys=ignore_keys)
        if sig in seen:
            removed += 1
            continue
        seen.add(sig)
        unique_rows.append(row)

    return unique_rows, removed

def plot_audio(audio: np.ndarray, sr: int, y_max: int = 12000) -> plt.Figure:
    """Spectrogram of a single recording."""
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
    """Plot original audio spectrogram alongside cut active segments."""
    if cut_segments:
        cut_audio = np.vstack(cut_segments)
    else:
        cut_audio = np.empty(
            (0, original.shape[1] if original.ndim == 2 else 1), dtype=np.float64
        )

    if layout == "horizontal":
        fig, (ax_orig, ax_cut) = plt.subplots(1, 2, figsize=(16.0, 6.5), sharey=True)
        ax_cut.set_ylabel("")
    else:
        fig, (ax_orig, ax_cut) = plt.subplots(2, 1, figsize=(10.0, 10.0), sharex=False)

    _draw_spectrogram(ax_orig, original, sr, y_max=y_max, title="Original")
    _draw_spectrogram(
        ax_cut,
        cut_audio,
        sr,
        y_max=y_max,
        title=f"Cut ({len(cut_segments)} segment(s), {len(cut_audio) / sr:.2f}s total)",
    )

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    input_dir = Path(resolve_input(f"{DATA_DIR}/{INPUT}"))
    out_dir = Path(resolve_output(f"{DATA_DIR}/{OUTPUT}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    settings, file_thresholds = load_config(Path(DATA_DIR))

    for src_path in sorted(input_dir.glob("*.parquet")):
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
        type_name = path.stem
        type_thresholds = file_thresholds.get(normalize_type_name(type_name), {})
        cropped_rows: list[dict] = []

        for seg_idx, row_idx in iter_segment_rows(src._segments):
            threshold_obj = type_thresholds.get(row_idx)
            if threshold_obj is None:
                print(f"  [skip] seg {seg_idx}, row {row_idx}: no threshold configured")
                continue

            if not (0 <= row_idx < len(raw_df)):
                print(
                    f"  [skip] seg {seg_idx}, row {row_idx}: row index out of bounds "
                    f"for dataframe with {len(raw_df)} rows"
                )
                continue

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

            notes: list[str] = list(rec.warnings)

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

            win_samples = max(1, int(round(0.1 * row_sr)))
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
            segments = [data[start:end] for start, end in zip(edges[0::2], edges[1::2])]

            if len(edges) == 0:
                print(
                    f"  [skip] seg {seg_idx}, row {row_idx}: no samples exceeded threshold"
                )
                continue

            cropped_rows.extend(
                build_schema_matched_rows(
                    orig_row=orig_row,
                    edges=edges,
                    x_col=x_col,
                    y_col=y_col,
                    seg_idx=seg_idx,
                    row_idx=row_idx,
                    n_samples=n,
                    slice_other_arrays=True,
                )
            )

            # Optional diagnostic plot per segment row
            # fig = plot_original_and_cut(data, segments, sr=int(round(row_sr)))
            # fig.savefig(out_dir / f"{type_name}_seg{seg_idx}_row{row_idx}.png")
            # plt.close(fig)

        if cropped_rows:
            out_path = out_dir / f"{path.stem}_cropped.parquet"
            pd.DataFrame(cropped_rows).to_parquet(out_path, index=False)
            print(f"  saved {len(cropped_rows)} cropped row(s) -> {out_path}")
        else:
            print(f"  [skip save] no active segments found for {path.name}")