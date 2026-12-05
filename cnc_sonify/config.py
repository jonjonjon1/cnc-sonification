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


COMMON_SCHEMA = {
    "metadata_columns": [
        "d", "z", "ap", "ae", "n", "f", "type", "break",
        "sample_freq",
    ],
    "accel_token": "Acel",
    "power_column": "Vatimetro",
    "preferred_pairs": [
        ("AcelX", "AcelY"),
        ("PortaAcelX", "PortaAcelY"),
    ],
    "default_fs": 4096.0,
    "defect_column": "break",
    "defect_metadata_key": "break",
    "defect_positive_values": [
        "1", "true", "yes", "y", "t", "break", "broken",
        "broke", "defect", "defective", "bad", "failed",
        "fail", "worn", "damaged", "tool_break",
    ],
    "defect_negative_values": [
        "0", "false", "no", "n", "f", "ok", "okay",
        "good", "healthy", "fine", "none", "stable",
        "pass", "passed", "new", "intact", "normal",
    ],
    "metadata_json_key": "cnc_metadata",
    "id_name_tokens": ["id", "recording", "segment", "run"],
    "variable_columns": None,
}


# FORMAT 1: one row per recording, channels stored as arrays
SCHEMA_ROW = {
    **COMMON_SCHEMA,
    "format": "row",
    "layout": "row",
    "fs_column": "sample_freq",
    "fs_metadata_key": "sample_freq",
    "segment_columns": None,
}


# FORMAT 2: one row per sample, ordinary scalar channels
SCHEMA_SAMPLES = {
    **COMMON_SCHEMA,
    "format": "samples",
    "layout": "samples",
    "fs_column": "sample_freq",
    "fs_metadata_key": "sample_freq",
    "segment_columns": None,
}


# FORMAT 3: one row per accelerometer time step,
# with current channels measured on a separate time axis
SCHEMA_TIMESTAMPED = {
    **COMMON_SCHEMA,
    "format": "timestamped",
    "layout": "timestamped",

    # Source recording identification
    "source_column": "source_file",

    # Independent time axes
    "timestamp_columns": {
        "accel": "Timestamps - Acc",
        "current": "Timestamps - Current",
    },

    # Channel groups
    "channel_groups": {
        "accel": {
            "name_tokens": ["Accelerometer"],
            "timestamp_key": "accel",
        },
        "current": {
            "name_tokens": ["Current"],
            "timestamp_key": "current",
        },
    },

    # The current columns are sparse on the accelerometer row grid.
    # Null values must be excluded together with their timestamps.
    "sparse_channels": True,

    # The two timestamp axes determine their own sampling rates.
    "fs_column": None,
    "fs_metadata_key": None,

    # Never use ordinary metadata-based segmentation for this format.
    "segment_columns": ["source_file"],
}


SCHEMA_PROFILES = {
    "row": SCHEMA_ROW,
    "samples": SCHEMA_SAMPLES,
    "timestamped": SCHEMA_TIMESTAMPED,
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

