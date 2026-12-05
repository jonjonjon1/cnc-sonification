from __future__ import annotations

import argparse
import traceback

import matplotlib.pyplot as plt
from pathlib import Path

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.loader import ParquetSource, ParquetReadError, SchemaError
from cnc_sonify.paths import resolve_input, resolve_output
from cnc_sonify.core import SonifySettings
from cnc_sonify.cli import add_audio_arguments

def parse_args():
    ap = argparse.ArgumentParser(
        description="Sonify timestamped CNC parquet data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ap.add_argument("input", type=Path, default=Path("../../../datasets/processed_piecuch_2025/raw_timeseries.parquet"),
                    help="path to the large parquet file")
    
    ap.add_argument("-o", "--out", type=Path, default=None,
                        help="write one WAV here (requires exactly one recording)")
    
    ap.add_argument("--out-dir", type=Path, default=Path("timestamped"),
                    help="where to write the WAVs")

    ap.add_argument("--speeds", type=float, nargs="+", default=[1.0],
                        help="playback speeds to render")

    ap.add_argument("--drone-sources", nargs="+", default=["auto", "off"],
                    help="drone source modes to render")

    add_audio_arguments(ap)

    return ap.parse_args()

def main():
    args = parse_args()

    data_path = resolve_input(args.input)
    output_path = resolve_output(args.out_dir)

    try:
        src = ParquetSource(data_path)

    except ParquetReadError as exc:
        print(f"[skip] {exc.summary()}")
        if args.debug:
            print(exc.traceback_text)
        return

    except SchemaError as exc:
        print(f"[skip] {data_path}\n       {exc}")
        if args.debug:
            traceback.print_exc()
        return

    pass

if __name__=="__main__":
    main()