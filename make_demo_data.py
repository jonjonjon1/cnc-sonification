#!/usr/bin/env python3
"""Create the synthetic demo parquet files in data/demo/.

One file per real schema type (type1 with Vatimetro, type2 with AcelZ, type5
with the Porta/Carnero sensor set), each with several recordings of 20 s at
4096 Hz and a mix of healthy and broken tools. Both physical layouts are
covered: type2 is written one row per sample, the others one row per recording.
"""

from cnc_sonify.synth_data import main

if __name__ == "__main__":
    main()

