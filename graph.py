#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from cnc_sonify.core import SonifySettings, sonify_recording, write_wav
from cnc_sonify.loader import ParquetReadError, ParquetSource, SchemaError, Recording
from cnc_sonify.paths import resolve_input, resolve_output
from cnc_sonify.cli import add_audio_arguments
from cnc_sonify.config import SCHEMA_TIMESTAMPED as SCHEMA


def parse_args():
    ap = argparse.ArgumentParser(
        description="Sonify CNC accelerometer parquet recordings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "input", type=Path, default=Path("data/ideko/processed"),
        help="directory containing .parquet files",
    )
    ap.add_argument("-o", "--out", type=Path, default=None,
                        help="write one WAV here (requires exactly one recording)")
    ap.add_argument("--out-dir", type=Path, default=Path("output/ideko"),
                        help="directory for per-recording WAVs and spectrograms")
    ap.add_argument("--speeds", type=float, nargs="+", default=[2.0, 4.0],
                        help="playback speeds to render")
    ap.add_argument("--drone-sources", nargs="+", default=["auto", "off"],
                        help="drone source modes to render")
    add_audio_arguments(ap)
    return ap.parse_args()


def _fmt_vars(variables: dict, limit: int = 6) -> str:
    if not variables:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in list(variables.items())[:limit])


def sonify(src: ParquetSource, settings: SonifySettings, rec: Recording):
    print(f"  {src.describe()}")
    status = rec.status
    print(
        f"  recording {rec.index + 1} of {src.n_recordings} · tool={status}"
        + (f" (break={rec.defective_raw!r})" if status == "unknown" else "")
    )
    print(f"  cutting variables: {_fmt_vars(rec.variables)}")
    try:
        return sonify_recording(rec, settings)
    except (ValueError, RuntimeError) as exc:
        print(f"  [skip] sonification failed: {exc}")
        return None


def plot_audio(
    audio: np.ndarray,
    sr: int,
    orig_fs: float = 25000.0,
    speed: float = 1.0,
    clamp_to_nyquist: bool = False,
):
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio

    y_top = 0.5 * float(orig_fs) * float(speed)
    if clamp_to_nyquist:
        y_top = min(y_top, sr / 2.0)

    if len(mono) >= 2:
        nperseg = min(2048, len(mono))
        noverlap = min(1536, max(0, nperseg - 1))
        freq, times, power = spectrogram(
            mono, fs=sr, nperseg=nperseg, noverlap=noverlap
        )
        ax.pcolormesh(
            times, freq, 10 * np.log10(power + 1e-12),
            shading="auto", cmap="magma", vmin=-110, vmax=-30,
        )
    else:
        ax.text(
            0.5, 0.5, "Too few samples for spectrogram",
            ha="center", va="center", transform=ax.transAxes,
        )

    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, y_top)
    ax.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def path_iter(
    data_path: Path,
    out_dir: Path,
    settings: SonifySettings,
    y_max: int,
    is_debug: bool = False,
    single_output: Path | None = None,
) -> int:
    try:
        src = ParquetSource(data_path, schema=SCHEMA)
    except ParquetReadError as exc:
        print(f"[skip] {exc.summary()}")
        if is_debug:
            print(exc.traceback_text)
        return 0
    except (SchemaError, FileNotFoundError) as exc:
        print(f"[skip] {data_path}: {exc}")
        if is_debug:
            traceback.print_exc()
        return 0

    if src.n_recordings == 0:
        print(f"[skip] {data_path.name}: no recordings")
        return 0
    written = 0

    for recording_index in range(src.n_recordings):
        try:
            rec = src.load(recording_index)
        except (IndexError, SchemaError) as exc:
            print(f"  [skip] recording {recording_index}: {exc}")
            if is_debug:
                traceback.print_exc()
            continue

        result = sonify(src, settings, rec)
        if result is None:
            continue

        health = "defective" if rec.defective is True else (
            "healthy" if rec.defective is False else "unknown"
        )
        name = f"{data_path.stem}_row{rec.index}_{health}"
        recording_dir = out_dir / data_path.stem / name
        wav_path = single_output if single_output is not None else recording_dir / f"{name}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        write_wav(wav_path, result)
        print(f"  L={result.left}  R={result.right}  drone={result.drone_label}")
        print(
            f"  -> {wav_path} ({result.duration_s:.2f} s at {result.sr} Hz, "
            f"{result.speed:g}x, source {result.source_duration_s:.1f} s)"
        )
        for note in result.notes:
            print(f"  note: {note}")

        if single_output is None:
            fig = plot_audio(
                result.audio,
                result.sr,
                orig_fs=rec.fs,
                speed=result.speed,
            )
            fig.savefig(recording_dir / f"{name}.png")
            plt.close(fig)
        written += 1
    return written


def main() -> None:
    args = parse_args()
    input_dir = Path(resolve_input(args.input))
    out_root = Path(resolve_output(args.out_dir))
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")
    parquet_files = sorted(input_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {input_dir}")

    total_recordings = 0
    for path in parquet_files:
        try:
            source = ParquetSource(path)
            total_recordings += source.n_recordings
        except Exception:
            # path_iter below prints the detailed read/loader error.
            continue
    if args.out is not None:
        if total_recordings != 1:
            raise ValueError(
                "--out can only be used when the input directory contains exactly one loadable recording "
                f"(found {total_recordings})."
            )
        if len(args.speeds) != 1 or len(args.drone_sources) != 1:
            raise ValueError("--out requires exactly one --speeds value and one --drone-sources value.")

    for drone_source in args.drone_sources:
        for speed in args.speeds:
            settings = SonifySettings(
                out_sr=args.sr,
                speed=speed,
                gain_vibration=args.vibration,
                gain_drone=args.drone,
                drone_source=drone_source,
                drone_engine=args.drone_engine,
                left=args.left,
                right=args.right,
            )
            out_dir = out_root / f"voltage_{drone_source}" / f"speed_{speed:g}"
            for parquet_path in parquet_files:
                path_iter(
                    parquet_path, out_dir, settings,
                    y_max=6000 if speed <= 2 else 12000,
                    is_debug=args.debug,
                    single_output=Path(resolve_output(args.out)) if args.out else None,
                )


if __name__ == "__main__":
    main()
