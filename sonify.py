#!/usr/bin/env python3
"""Command-line sonification, no UI.

    python sonify.py data/demo/type1_power.parquet -o out/healthy.wav --speed 4

One or more input files; the output name defaults to <input stem>.wav, and
``--row`` picks which recording of the file to play (default 0, always
reported). Channel names are written with --left / --right.
"""

from __future__ import annotations

import argparse
import traceback
from pathlib import Path

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.core import DRONE_SOURCES, SonifySettings, sonify_recording, write_wav
from cnc_sonify.loader import ParquetReadError, ParquetSource, SchemaError
from cnc_sonify.paths import resolve_input, resolve_output


def _fmt_vars(variables: dict, limit: int = 6) -> str:
    if not variables:
        return "-"
    items = list(variables.items())[:limit]
    return ", ".join(f"{k}={v}" for k, v in items)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sonify a CNC accelerometer parquet file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", type=Path, help="parquet file(s)")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="output .wav (only with a single input)")
    ap.add_argument("--out-dir", type=Path, default=Path("out"),
                    help="where to write the WAVs (relative to the project folder)")
    ap.add_argument("--row", type=int, default=0,
                    help="which recording of the file to play (0-based)")
    ap.add_argument("--left", default=None,
                    help="channel for the left ear (default: AcelX / PortaAcelX)")
    ap.add_argument("--right", default=None,
                    help="channel for the right ear (default: AcelY / PortaAcelY)")
    ap.add_argument("--speed", type=float, default=AUDIO_DEFAULTS["speed"],
                    help="playback speed-up factor, e.g. 1, 2, 4, 8")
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

    settings = SonifySettings(
        out_sr=args.sr, speed=args.speed,
        gain_vibration=args.vibration, gain_drone=args.drone,
        drone_source=args.drone_source, drone_engine=args.drone_engine,
        left=args.left, right=args.right,
    )
    out_dir = resolve_output(args.out_dir)

    for src_path in args.inputs:
        path = resolve_input(src_path)
        try:
            src = ParquetSource(path)
        except ParquetReadError as exc:
            print(f"[skip] {exc.summary()}")
            if args.debug:
                print(exc.traceback_text)
            continue
        except SchemaError as exc:
            print(f"[skip] {path}\n       {exc}")
            if args.debug:
                traceback.print_exc()
            continue
        except FileNotFoundError:
            print(f"[skip] {path}: file not found")
            continue

        print(f"{path.name}")
        print(f"  {src.describe()}")
        try:
            rec = src.load(args.row)
        except (IndexError, SchemaError) as exc:
            print(f"  [skip] {exc}")
            continue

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
            continue

        out = args.out if (args.out and len(args.inputs) == 1) \
            else out_dir / f"{path.stem}_row{rec.index}.wav"
        write_wav(out, res)
        print(f"  L={res.left}  R={res.right}  drone={res.drone_label}")
        print(f"  -> {out}  ({res.duration_s:.2f} s at {res.sr} Hz, "
              f"{res.speed:g}x, source {res.source_duration_s:.1f} s)")
        for note in res.notes:
            print(f"  note: {note}")


if __name__ == "__main__":
    main()
