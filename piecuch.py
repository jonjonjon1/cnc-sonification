from __future__ import annotations

import argparse
import traceback

import matplotlib.pyplot as plt
from pathlib import Path

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.loader import ParquetSource, ParquetReadError, SchemaError
from cnc_sonify.paths import resolve_input, resolve_output
from cnc_sonify.core import SonifySettings

SCHEMA = {
        # "auto" | "row" | "samples"
    "layout": "auto",

    # Columns that are never time series: cutting variables, the flag, the fs.
    # Everything else that holds a time series is detected as a channel.
    "metadata_columns": ["d", "z", "ap", "ae", "n", "f", "type", "break", "sample_freq"],

    # Any column whose name contains this token is an accelerometer channel.
    # Case-insensitive; keeps working for AcelX/Y/Z, PortaAcelX, CarneroAcelZ...
    "accel_token": "Acel",

    # Wattmeter / spindle power channel (exact name). ``None`` or absent -> the
    # drone is driven by an RMS envelope of the accelerometer channels instead.
    "power_column": "Vatimetro",

    # Preferred left/right pair, in priority order: the first pair whose two
    # names are both present wins. Falls back to the first two axes of the
    # first accelerometer group (X then Y then Z).
    "preferred_pairs": [("AcelX", "AcelY"), ("PortaAcelX", "PortaAcelY")],

    # Sample frequency: scalar column name, and/or file-metadata key.
    # Either may be missing; DEFAULT_FS is used as a last resort.
    "fs_column": "sample_freq",
    "fs_metadata_key": "sample_freq",
    "default_fs": 4096.0,

    # Defect flag (the real column is ``break``). Its value encoding is not
    # known yet: bool, 0/1 and strings are all accepted, case-insensitively.
    # Anything else is reported as status "unknown" together with the raw value.
    "defect_column": "break",
    "defect_metadata_key": "break",
    "defect_positive_values": [
        "1", "true", "yes", "y", "t", "break", "broken", "broke", "defect",
        "defective", "bad", "failed", "fail", "worn", "damaged", "tool_break",
    ],
    "defect_negative_values": [
        "0", "false", "no", "n", "f", "ok", "okay", "good", "healthy", "fine",
        "none", "stable", "pass", "passed", "new", "intact", "normal",
    ],

    # File-level parquet metadata key holding the metadata as a JSON object.
    "metadata_json_key": "cnc_metadata",

    # Columns that make a recording boundary in the "samples" layout. ``None``
    # means: every column that is not a detected signal channel. Set it to
    # e.g. ["n", "f", "break"] to be explicit, or to a recording-id column.
    "segment_columns": None,

    # Columns whose name looks like an identifier (``recording_id``, ``segment``)
    # are treated as metadata, never as a signal channel.
    "id_name_tokens": ["id", "recording", "segment", "run"],

    # Cutting variables to show in the UI. ``None`` means: every scalar
    # column / metadata entry that is not a signal, not fs and not the flag.
    "variable_columns": None,
}

AUDIO_DEFAULTS = {
    "out_sr": 48000,
    "drone_source": "off",
    "drone_engine": "auto",
}

def main():
    ap = argparse.ArgumentParser(
        description="Sonify a CNC accelerometer parquet file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--input", type=Path, default="../../datasets/processed_piecuch_2025/raw_timeseries.parquet",
                    help="dir containing .parquet files")
    ap.add_argument("-o", "--out", type=Path, default=None,
                    help="output .wav (only with a single input)")
    ap.add_argument("--out-dir", type=Path, default=Path("piecuch"),
                    help="where to write the WAVs (relative to the project folder)")
    ap.add_argument("--left", default=None,
                    help="channel for the left ear (default: AcelX / PortaAcelX)")
    ap.add_argument("--right", default=None,
                    help="channel for the right ear (default: AcelY / PortaAcelY)")
    ap.add_argument("--sr", type=int, default=AUDIO_DEFAULTS["out_sr"],
                    help="output sample rate (44100 or 48000)")
    ap.add_argument("--drone-source", type=str, default=AUDIO_DEFAULTS["drone_source"],
                    choices=["auto", "power", "envelope", "off"])
    ap.add_argument("--drone-engine", default=AUDIO_DEFAULTS["drone_engine"],
                    choices=["auto", "numpy", "strauss"])
    ap.add_argument("--debug", action="store_true",
                    help="print the full traceback and the columns found when a "
                         "file cannot be read")
    args = ap.parse_args()

    data_path = resolve_input(args.input)
    output_path = resolve_output(args.out_dir)

    try:
        src = ParquetSource(data_path)
    except ParquetReadError as exc:
        print(f"[skip] {exc.summary()}")
        if args.debug:
            print(exc.traceback_text)
    except SchemaError as exc:
        print(f"[skip] {data_path}\n       {exc}")
        if args.debug:
            traceback.print_exc()
    except FileNotFoundError:
        print(f"[skip] {data_path}: file not found")

    print(f"{data_path.name}")
    
    settings = SonifySettings(
        out_sr=args.sr, gain_vibration=args.vibration, gain_drone=args.drone,
        drone_source=args.drone_source, drone_engine=args.drone_engine,
        left=args.left, right=args.right,
    )

    pass

if __name__=="__main__":
    main()