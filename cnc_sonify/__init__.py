"""CNC accelerometer sonification prototype."""

from .config import AUDIO_DEFAULTS, SCHEMA
from .core import (
    DRONE_SOURCES,
    SonifyResult,
    SonifySettings,
    sonify_recording,
    wav_bytes,
    write_wav,
)
from .loader import (
    ParquetReadError,
    ParquetSource,
    Recording,
    RecordingInfo,
    SchemaError,
    default_channels,
    list_parquet_files,
    load_recording,
    load_source,
)
from .paths import PROJECT_ROOT, project_path, resolve_input, resolve_output

__all__ = [
    "SCHEMA", "AUDIO_DEFAULTS", "DRONE_SOURCES",
    "Recording", "RecordingInfo", "ParquetSource", "SchemaError",
    "ParquetReadError",
    "load_recording", "load_source", "list_parquet_files", "default_channels",
    "SonifySettings", "SonifyResult", "sonify_recording", "write_wav", "wav_bytes",
    "PROJECT_ROOT", "project_path", "resolve_input", "resolve_output",
]
