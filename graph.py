#!/usr/bin/env python3

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import argparse
import traceback
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.core import DRONE_SOURCES, SonifySettings, SonifyResult, sonify_recording, write_wav
from cnc_sonify.loader import ParquetReadError, ParquetSource, SchemaError
from cnc_sonify.paths import resolve_input, resolve_output

def _fmt_vars(variables: dict, limit: int = 6) -> str:
    if not variables:
        return "-"
    items = list(variables.items())[:limit]
    return ", ".join(f"{k}={v}" for k, v in items)

def sonify(src: ParquetSource, settings: SonifySettings, rec: int) -> SonifyResult:

    print(f"  {src.describe()}")

    status = rec.status
    print(f"  using row {rec.index} of {src.n_recordings - 1} "
            f"(recording {rec.index + 1} of {src.n_recordings}) · "
            f"tool={status}"
            + (f" (break={rec.defective_raw!r})" if status == "unknown" else ""))
    print(f"  cutting variables: {_fmt_vars(rec.variables)}")

    try:
        res = sonify_recording(rec, settings)
    except ValueError as exc:
        print(f"  [skip] {exc}")

    return res

# Copied from app.py

def plot_audio(audio: np.ndarray, sr: int, y_max: int=12000):
    """Waveform envelope (both channels) + spectrogram of the mix."""
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    t = np.arange(len(audio)) / sr

    mono = audio.mean(axis=1)
    f, tt, sxx = spectrogram(mono, fs=sr, nperseg=2048, noverlap=1536)
    ax.pcolormesh(tt, f, 10 * np.log10(sxx + 1e-12), shading="auto",
                   cmap="magma", vmin=-110, vmax=-30)
    ax.set_ylabel("frequency (Hz)")
    ax.set_xlabel("time (s)")
    ax.set_ylim(0, min(y_max, sr / 2))
    ax.tick_params(labelsize=6)

    fig.tight_layout()
    return fig


def path_iter(data_path: Path, out_dir: Path, settings: SonifySettings, y_max: int, is_debug: bool=False) -> None:
    try:
        src = ParquetSource(data_path)
    except ParquetReadError as exc:
        print(f"[skip] {exc.summary()}")
        if is_debug:
            print(exc.traceback_text)
    except SchemaError as exc:
        print(f"[skip] {data_path}\n       {exc}")
        if is_debug:
            traceback.print_exc()
    except FileNotFoundError:
        print(f"[skip] {data_path}: file not found")

    print(f"{data_path.name}")

    for row in range(src.n_recordings):
        try:
            rec = src.load(row)
        except (IndexError, SchemaError) as exc:
            print(f"  [skip] {exc}")

        res = sonify(src, settings, rec)
        if rec.defective is not None:
            health_status = "defective" if rec.defective else "healthy"
        else: raise ValueError(f"MISSING DEFECTIVE STATUS FOR RECORDING {data_path.stem}_row{rec.index}")
        rec_name = f"{data_path.stem}_row{rec.index}_{health_status}"
        out = out_dir / data_path.stem / rec_name
        write_wav((out / f"{rec_name}.wav"), res)
        print(f"  L={res.left}  R={res.right}  drone={res.drone_label}")
        print(f"  -> {out}  ({res.duration_s:.2f} s at {res.sr} Hz, "
                f"{res.speed:g}x, source {res.source_duration_s:.1f} s)")
        for note in res.notes:
            print(f"  note: {note}")
        fig = plot_audio(res.audio, res.sr, y_max=y_max)
        fig.savefig((out / f"{rec_name}.png"))
        plt.close()

def main():
    ap = argparse.ArgumentParser(
        description="Sonify a CNC accelerometer parquet file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("input_dir", type=Path, help="dir containing .parquet files")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="output .wav (only with a single input)")
    ap.add_argument("--out-dir", type=Path, default=Path("out"),
                    help="where to write the WAVs (relative to the project folder)")
    ap.add_argument("--left", default=None,
                    help="channel for the left ear (default: AcelX / PortaAcelX)")
    ap.add_argument("--right", default=None,
                    help="channel for the right ear (default: AcelY / PortaAcelY)")
    ap.add_argument("--sr", type=int, default=AUDIO_DEFAULTS["out_sr"],
                    help="output sample rate (44100 or 48000)")
    ap.add_argument("--vibration", type=float, default=AUDIO_DEFAULTS["gain_vibration"])
    ap.add_argument("--drone", type=float, default=AUDIO_DEFAULTS["gain_drone"],
                    help="drone level (0 turns the layer silent)")
    ap.add_argument("--drone-source", default=AUDIO_DEFAULTS["drone_source"],
                    choices=list(DRONE_SOURCES),
                    help="'auto' uses Vatimetro when present, else the accelerometer "
                         "RMS envelope; 'off' disables the drone")
    ap.add_argument("--drone-engine", default=AUDIO_DEFAULTS["drone_engine"],
                    choices=["auto", "numpy", "strauss"])
    ap.add_argument("--debug", action="store_true",
                    help="print the full traceback and the columns found when a "
                         "file cannot be read")
    args = ap.parse_args()

    for speed, y_max in zip((2.0, 4.0), (6000, 12000)):
        settings = SonifySettings(
            out_sr=args.sr, speed=speed,
            gain_vibration=args.vibration, gain_drone=args.drone,
            drone_source=args.drone_source, drone_engine=args.drone_engine,
            left=args.left, right=args.right,
        )
        out_dir = resolve_output(args.out_dir) / f"voltage_{args.drone_engine}" / f"speed_{int(speed)}"
        for src_path in args.input_dir.glob("*.parquet"):
            data_path = resolve_input(src_path)
            path_iter(data_path, out_dir, settings, y_max, is_debug=args.debug)

if __name__=="__main__":
    main()