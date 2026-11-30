"""Schema configuration — THE ONE PLACE TO ADAPT TO YOUR DATA.

Everything the loader assumes about the parquet files lives here. If the real
files use different column names, change them in this dict and nothing else.

What one file holds
-------------------
Each parquet file contains **all recordings of one experiment type**. A file
also holds the cutting variables of every recording, a sample frequency, a
flag saying whether the tool was broken/defective, and one or more observation
channels sampled at that frequency:

* accelerometer channels — any column whose name contains ``Acel``
  (``AcelX``/``AcelY``/``AcelZ``, ``PortaAcelX``/``CarneroAcelX``, ...)
* the wattmeter / spindle power channel ``Vatimetro`` — **optional**

Column sets seen so far in the real data (each file is one of these)::

    d, z, ap, ae, n, f, type, break, sample_freq, AcelX, AcelY, Vatimetro
    d, z, ap, ae, n, f, type, break, sample_freq, AcelX, AcelY, AcelZ
    d, z, ap, ae, n, f, type, break, sample_freq,
        PortaAcelX, PortaAcelY, PortaAcelZ, CarneroAcelX, CarneroAcelY, CarneroAcelZ

Layouts (auto-detected, and forced with ``layout``)
--------------------------------------------------
``row``     One row per recording: the channel columns hold arrays (parquet
            list columns, or object columns of numpy arrays) and the metadata
            lives in the scalar columns of the same row.

``samples`` One row per sample: the channel columns are plain floats. Metadata
            is either a constant scalar column (a file with several recordings
            therefore repeats it) or a JSON object in the parquet file-level
            metadata under ``metadata_json_key``. Several recordings in one
            file are found by splitting the rows wherever the metadata columns
            change value — so consecutive recordings must differ in at least
            one cutting variable (or set ``segment_columns`` explicitly).
"""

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

# --------------------------------------------------------------------------
# Audio defaults (the UI and CLI override these; they are not schema related)
# --------------------------------------------------------------------------
AUDIO_DEFAULTS = {
    "out_sr": 48000,        # output sample rate, Hz (44.1k also fine)
    "speed": 2.0,           # playback speed-up factor: 1, 2, 4, 8 ...
    "gain_vibration": 0.8,  # audified left/right level
    "gain_drone": 0.25,     # drone level
    "drone_source": "auto", # "auto" | "power" | "envelope" | "off"
    "drone_engine": "auto", # "auto" | "numpy" | "strauss"
    "drone_base_hz": 65.41, # C2, the pitch the drone sits at when power is low
    "drone_span_semitones": 18.0,  # pitch rise over the full control range
    "envelope_window_s": 0.05,     # RMS window for the envelope-driven drone
    "peak": 0.95,
}

