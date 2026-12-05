"""Parquet loading: channel discovery, recording selection, both layouts.

The loader makes no assumption about which channels exist. It reads the file,
treats every column that is not a known metadata column (see ``SCHEMA``) and
that holds a time series as a channel, splits accelerometer channels (name
contains ``Acel``) from the optional power channel (``Vatimetro``), and exposes
the individual recordings of a file.

Typical use::

    from cnc_sonify.loader import ParquetSource

    src = ParquetSource("data/demo/type1_power.parquet")
    print(src.describe())
    for info in src.infos():
        print(info.index, info.status, info.variables)
    rec = src.load(2)
    rec.channels["PortaAcelX"], rec.default_left, rec.default_right
"""

from __future__ import annotations

from typing import Any

import json
import re
import traceback
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from time import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

MAX_SEGMENTS = 2000   # above this, samples-layout segmentation falls back to grouping

# The physical column pandas/pyarrow writes when a DataFrame with a non-default
# index is saved (one per index level).
_INDEX_COLUMN_RE = re.compile(r"^__index_level_\d+__$")


class SchemaError(RuntimeError):
    """Raised when a file holds no usable signal channel."""


class ParquetReadError(RuntimeError):
    """A parquet file could not be read at all.

    Carries the original exception type and message, every column that could be
    listed from the file and the formatted traceback, so the UI and the CLI can
    show all of it instead of a bare ``KeyError``.
    """

    def __init__(self, path: str | Path, exc: BaseException,
                 columns: list[str] | None = None):
        self.path = str(path)
        self.name = Path(self.path).name
        self.exception_type = type(exc).__name__
        self.exception_message = str(exc)
        self.columns = list(columns or [])
        self.original = exc
        self.traceback_text = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__)
        )
        super().__init__(self.summary())

    def summary(self) -> str:
        if self.columns:
            cols = ", ".join(self.columns)
            listed = f"{len(self.columns)} column(s): {cols}"
        else:
            listed = "none could be listed (the file could not be opened)"
        message = self.exception_message.replace("\n", "\n                  ")
        return (f"{self.name}: could not be read\n"
                f"       exception: {self.exception_type}: {message}\n"
                f"       columns found: {listed}")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


def _cell_length(value: Any) -> int:
    if value is None:
        return 0
    if _is_sequence(value):
        try:
            return int(np.asarray(value).reshape(-1).size)
        except (TypeError, ValueError):
            return 0
    return 1 if isinstance(value, (int, float, np.number)) else 0


def _to_array(value: Any) -> np.ndarray:
    """Turn a cell of a list-typed column into a flat float array."""
    if value is None:
        return np.empty(0, dtype=float)
    if isinstance(value, (str, bytes)):
        return np.empty(0, dtype=float)
    return np.asarray(value, dtype=float).reshape(-1)


def _is_list_type(t: pa.DataType) -> bool:
    return (pa.types.is_list(t) or pa.types.is_large_list(t)
            or pa.types.is_fixed_size_list(t))


def _as_python(value: Any) -> Any:
    """numpy/pyarrow scalar -> plain Python value, for display and JSON."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, bytes):
        try:
            return value.decode()
        except UnicodeDecodeError:
            return repr(value)
    if value is pd.NaT:
        return None
    return value


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _looks_like_id(name: str, schema: dict) -> bool:
    low = name.strip().lower()
    for token in schema.get("id_name_tokens", []):
        if low == token or low.endswith("_" + token) or low.startswith(token + "_") \
                or f"_{token}_" in low:
            return True
    return False


def _parse_flag(value: Any, schema: dict) -> bool | None:
    """Best-effort bool from bool / 0-1 / "OK"-"break"-style values.

    Returns ``None`` when the encoding is not recognised; the caller then shows
    status "unknown" and quotes the raw value.
    """
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) != 0.0
    text = str(value).strip().lower()
    if text in schema["defect_positive_values"]:
        return True
    if text in schema["defect_negative_values"]:
        return False
    return None


def _file_metadata(pf: pq.ParquetFile, schema: dict) -> dict[str, Any]:
    """Decode the JSON blob stored in the parquet file-level metadata."""
    raw = (pf.metadata.metadata or {}).get(schema["metadata_json_key"].encode())
    if not raw:
        return {}
    try:
        decoded = json.loads(raw.decode())
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _pandas_index_columns(schema: pa.Schema) -> list[str]:
    """Index column names declared by the pandas metadata, in metadata order.

    Entries may name a column that is not physically present (stale metadata
    after a filter / concat / drop); those are returned too, and simply have
    nothing to drop later.
    """
    raw = (schema.metadata or {}).get(b"pandas")
    if not raw:
        return []
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(meta, dict):
        return []
    out: list[str] = []
    for entry in meta.get("index_columns") or []:
        # dicts describe a RangeIndex / RangeIndex start-stop-step: no column
        if isinstance(entry, str) and entry not in out:
            out.append(entry)
    return out


def _read_frame(table: pa.Table) -> tuple[pd.DataFrame, list[str]]:
    """Arrow table -> DataFrame that keeps every physical column as a column.

    ``to_pandas()`` silently moves the columns pandas recognises as an index out
    of the frame while the arrow schema still lists them, so indexing the frame
    by a schema name raised ``KeyError: '__index_level_0__'``. Reading with
    ``ignore_metadata=True`` leaves all physical columns in place; the index
    columns are then dropped explicitly, because an index is never a signal, a
    cutting variable or a recording boundary — the row order in the file is the
    sample order.
    """
    names = list(table.schema.names)
    index_cols = [n for n in names if _INDEX_COLUMN_RE.match(n)]
    for name in _pandas_index_columns(table.schema):
        if name in names and name not in index_cols:
            index_cols.append(name)
    index_cols = [n for n in names if n in set(index_cols)]

    df = table.to_pandas(ignore_metadata=True)
    drop = [c for c in index_cols if c in df.columns]
    if drop:
        df = df.drop(columns=drop)
    return df.reset_index(drop=True), index_cols


def _axis_rank(name: str) -> tuple[int, str]:
    low = name.lower()
    for rank, axis in enumerate("xyz"):
        if low.endswith(axis):
            return rank, low
    return 9, low


def default_channels(accel: list[str], schema: dict) -> tuple[str, str]:
    """Pick the default left/right pair out of the detected accelerometer channels.

    Priority: the configured pairs (``AcelX``/``AcelY``, then
    ``PortaAcelX``/``PortaAcelY``), then the first X/Y pair of the first sensor
    group (so ``CarneroAcelX``/``CarneroAcelY`` work too), then the first two
    channels, then the only channel twice.
    """
    if not accel:
        raise SchemaError("no accelerometer channel detected")

    for left, right in schema.get("preferred_pairs", []):
        if left in accel and right in accel:
            return left, right

    token = schema.get("accel_token", "Acel").lower()
    groups: dict[str, list[str]] = {}
    for name in accel:
        idx = name.lower().find(token)
        prefix = name[:idx] if idx > 0 else ""
        groups.setdefault(prefix, []).append(name)

    for names in groups.values():
        ordered = sorted(names, key=_axis_rank)
        has_x = any(n.lower().endswith("x") for n in ordered)
        has_y = any(n.lower().endswith("y") for n in ordered)
        if has_x and has_y and len(ordered) >= 2:
            left = next(n for n in ordered if n.lower().endswith("x"))
            right = next(n for n in ordered if n.lower().endswith("y"))
            return left, right
        if len(ordered) >= 2:
            return ordered[0], ordered[1]

    if len(accel) == 1:
        return accel[0], accel[0]
    return accel[0], accel[1]


# --------------------------------------------------------------------------
# data holders
# --------------------------------------------------------------------------
@dataclass
class RecordingInfo:
    """Cheap description of one recording, for the selector without loading it."""

    index: int
    defective: bool | None
    defective_raw: Any
    variables: dict[str, Any]
    n_samples: int
    duration_s: float
    layout: str

    @property
    def status(self) -> str:
        if self.defective is None:
            return "unknown"
        return "DEFECTIVE" if self.defective else "healthy"

    def label(self, max_vars: int = 4) -> str:
        """One-line selector label: row index, break status, cutting variables."""
        bits = [f"row {self.index}", self.status]
        if self.defective is None and self.defective_raw is not None:
            bits.append(f"break={self.defective_raw!r}")
        if self.variables:
            shown = list(self.variables.items())[:max_vars]
            bits.append(", ".join(f"{k}={v}" for k, v in shown))
        bits.append(f"{self.n_samples:,} samples / {self.duration_s:.1f} s")
        return " · ".join(bits)


@dataclass
class Recording:
    """One machine recording, already unpacked into flat arrays."""

    path: str
    index: int
    fs: float
    channels: dict[str, np.ndarray]
    accel_channels: list[str]
    power_channel: str | None
    defective: bool | None
    defective_raw: Any
    variables: dict[str, Any] = field(default_factory=dict)
    layout: str = ""
    default_left: str = ""
    default_right: str = ""
    warnings: list[str] = field(default_factory=list)
    # Timestamp-aware datasets retain the original independent time axes.
    # ``channels`` remains aligned to the accelerometer timeline for the
    # existing sonification API; ``raw_channels`` preserves native samples.
    channel_times: dict[str, np.ndarray] = field(default_factory=dict)
    channel_fs: dict[str, float] = field(default_factory=dict)
    raw_channels: dict[str, np.ndarray] = field(default_factory=dict)
    timestamps: np.ndarray | None = None

    @property
    def left(self) -> np.ndarray:
        return self.channels[self.default_left]

    @property
    def right(self) -> np.ndarray:
        return self.channels[self.default_right]

    @property
    def n_samples(self) -> int:
        return int(len(next(iter(self.channels.values())))) if self.channels else 0

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def status(self) -> str:
        if self.defective is None:
            return "unknown"
        return "DEFECTIVE" if self.defective else "healthy"

    def info(self) -> RecordingInfo:
        return RecordingInfo(self.index, self.defective, self.defective_raw,
                             self.variables, self.n_samples, self.duration_s,
                             self.layout)


# --------------------------------------------------------------------------
# the file
# --------------------------------------------------------------------------
class ParquetSource:
    """One parquet file: channel discovery + per-recording access.

    Attributes
    ----------
    layout        "row" or "samples", as detected.
    columns       every data column in the file (pandas index columns excluded).
    file_columns  every column name as stored in the file, index columns included.
    index_columns pandas index columns found in the file and ignored.
    channels      every column detected as a time series, in file order.
    accel_channels  the subset whose name contains ``SCHEMA['accel_token']``.
    power_channel  ``"Vatimetro"`` when present, else ``None``.
    fs            sample frequency used for display (per recording if it varies).
    """

    _INIT_SAMPLE_ROWS = 2_048

    def __init__(self, path: str | Path, schema: dict | None = None):
        self.path = Path(path)
        self.schema = dict(schema)
        # Defaults for the independent-clock parquet format. Existing SCHEMA
        # files need not be edited just to gain automatic detection.
        self.schema.setdefault("timestamp_columns", {
            "accel": "Timestamps - Acc",
            "current": "Timestamps - Current",
        })
        self.schema.setdefault("source_column", "source_file")
        self.schema.setdefault("channel_groups", {
            "accel": {"name_tokens": ["Accelerometer"]},
            "current": {"name_tokens": ["Current"]},
        })
        self.warnings: list[str] = []
        self._infos: list[RecordingInfo] | None = None
        self._segments: list[tuple[int, int]] | None = None
        self._df_cache: pd.DataFrame | None = None

        pf: pq.ParquetFile | None = None
        try:
            pf = pq.ParquetFile(str(self.path))
            self._file_meta = _file_metadata(pf, self.schema)
            self.file_columns = list(pf.schema_arrow.names)

            sample_df, self.index_columns = self._read_sample(
                pf, max_rows=self._INIT_SAMPLE_ROWS
            )
            self._sample_df = sample_df
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 - every read failure is reported alike
            columns = list(pf.schema_arrow.names) if pf is not None else []
            raise ParquetReadError(self.path, exc, columns) from exc

        # Column names as stored in the file, and the data columns actually used
        # (index columns removed; they are not signals, variables or boundaries).
        self.columns = list(self._sample_df.columns)
        if self.index_columns:
            listed = ", ".join(f"`{c}`" for c in self.index_columns)
            self.warnings.append(
                f"ignoring the pandas index column(s) {listed}: an index is not a "
                f"signal; the row order in the file is the sample order"
            )

        list_types = {
            f.name
            for f in pf.schema_arrow
            if _is_list_type(f.type) and f.name in self._sample_df.columns
        }
        self.layout = self._detect_layout(list_types)
        self.timestamp_columns = self.schema.get("timestamp_columns", {
            "accel": "Timestamps - Acc",
            "current": "Timestamps - Current",
        })
        self.channels = self._detect_channels()
        accel = self._accelerometer_channels()
        if not accel:
            if self.channels:
                accel = list(self.channels)
                self.warnings.append(
                    f"no column name contains '{self.schema.get('accel_token')}'; "
                    f"treating every detected channel as an accelerometer: {self.channels}"
                )
            else:
                raise SchemaError(
                    f"{self.path.name}: no signal channel detected. "
                    f"Columns found: `{self.columns}`. "
                    f"Expected at least one time-series column besides the metadata "
                    f"columns {self.schema['metadata_columns']} "
                    f"(an accelerometer channel contains '{self.schema.get('accel_token')}'). "
                    f"Fix the names in cnc_sonify/config.py -> SCHEMA."
                )
        self.accel_channels = accel

        power_col = self.schema.get("power_column")
        self.power_channel = power_col if power_col in self.channels else None
        if (
            power_col
            and self.power_channel is None
            and power_col in self.columns
            and power_col not in self.schema["metadata_columns"]
        ):
            self.warnings.append(
                f"column '{power_col}' does not hold a usable time series; "
                f"the drone will use the accelerometer envelope instead"
            )

        self.default_left, self.default_right = default_channels(accel, self.schema)
        self.fs = self._file_fs()
        # Release the small initial sample after discovery is complete.
        del self._sample_df

    @property
    def _df(self) -> pd.DataFrame:
        """Lazy full-file DataFrame fallback for backwards compatibility."""
        if self._df_cache is None:
            pf = pq.ParquetFile(str(self.path))
            self._df_cache, _ = _read_frame(pf.read())
        return self._df_cache

    def _open_pf(self) -> pq.ParquetFile:
        return pq.ParquetFile(str(self.path))

    def _read_sample(
        self, pf: pq.ParquetFile, max_rows: int = 2_048
    ) -> tuple[pd.DataFrame, list[str]]:
        if pf.metadata.num_rows == 0:
            return _read_frame(pa.Table.from_batches([], schema=pf.schema_arrow))

        # Probe with a tiny batch first in case rows contain huge arrays.
        probe_size = min(16, max_rows, pf.metadata.num_rows)
        probe_batch = next(
            pf.iter_batches(batch_size=probe_size, columns=list(pf.schema_arrow.names)),
            None,
        )
        if probe_batch is None:
            return _read_frame(pa.Table.from_batches([], schema=pf.schema_arrow))

        probe_df, idx_cols = _read_frame(pa.Table.from_batches([probe_batch]))

        # Estimate whether rows are heavy (e.g., list columns with large element counts).
        heavy_row = False
        for col in probe_df.columns:
            if len(probe_df[col]) > 0 and _cell_length(probe_df[col].iloc[0]) > 1_024:
                heavy_row = True
                break

        if heavy_row or max_rows <= probe_size:
            return probe_df.iloc[:max_rows].reset_index(drop=True), idx_cols

        target_rows = min(max_rows, pf.metadata.num_rows)
        batch = next(
            pf.iter_batches(batch_size=target_rows, columns=list(pf.schema_arrow.names)),
            None,
        )
        if batch is None:
            return probe_df, idx_cols
        if batch.num_rows > target_rows:
            batch = batch.slice(0, target_rows)
        return _read_frame(pa.Table.from_batches([batch]))

    def _iter_row_range(
        self,
        pf: pq.ParquetFile,
        start: int,
        end: int,
        columns: list[str],
        batch_size: int = 50_000,
    ):
        """Yield ``(batch_start_row, df_slice)`` for rows in ``[start, end)``."""
        if end <= start or not columns:
            return

        cursor = 0
        for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
            b_start = cursor
            b_end = cursor + batch.num_rows
            cursor = b_end

            if b_end <= start:
                continue
            if b_start >= end:
                break

            slice_start = max(0, start - b_start)
            slice_end = min(batch.num_rows, end - b_start)
            if slice_end > slice_start:
                sub_batch = batch.slice(slice_start, slice_end - slice_start)
                df_sub, _ = _read_frame(pa.Table.from_batches([sub_batch]))
                yield b_start + slice_start, df_sub

    def _read_row_range(
        self,
        pf: pq.ParquetFile,
        start: int,
        end: int,
        columns: list[str],
        batch_size: int = 50_000,
    ) -> pd.DataFrame:
        parts = [
            df_sub
            for _, df_sub in self._iter_row_range(
                pf, start, end, columns=columns, batch_size=batch_size
            )
        ]
        if not parts:
            return pd.DataFrame(columns=columns)
        if len(parts) == 1:
            return parts[0].reset_index(drop=True)
        return pd.concat(parts, ignore_index=True)

    # -- detection ---------------------------------------------------------
    def _detect_layout(self, list_types: set[str]) -> str:
        # The dual-clock format must be identified before ordinary scalar
        # sample detection: timestamp columns are not signal channels.
        ts_cfg = self.schema.get("timestamp_columns", {
            "accel": "Timestamps - Acc", "current": "Timestamps - Current"
        })
        ts_names = set(ts_cfg.values()) if isinstance(ts_cfg, dict) else set()
        if ts_names and ts_names.issubset(set(self.columns)):
            return "timestamped"

        meta = set(self.schema.get("metadata_columns", []))
        has_arrays = any(
            name in list_types and len(self._sample_df) > 0
            and _cell_length(self._sample_df[name].iloc[0]) > 1
            for name in self.columns if name not in meta
        )
        detected = "row" if has_arrays else "samples"
        forced = self.schema.get("layout", "auto")
        if forced in ("row", "samples") and forced != detected:
            self.warnings.append(
                f"SCHEMA layout '{forced}' conflicts with detected '{detected}'; "
                f"using detected layout"
            )
        elif forced not in ("auto", "row", "samples", "timestamped"):
            raise SchemaError(f"Unknown layout {forced!r}")
        return detected

    def _accelerometer_channels(self) -> list[str]:
        token = str(self.schema.get("accel_token", "Acel")).lower()
        group_cfg = self.schema.get("channel_groups", {})
        accel_tokens = group_cfg.get("accel", {}).get("name_tokens", [])
        if self.layout == "timestamped" and accel_tokens:
            return [c for c in self.channels
                    if any(t.lower() in c.lower() for t in accel_tokens)]
        return [c for c in self.channels if token in c.lower()]

    def _current_channels(self) -> list[str]:
        group_cfg = self.schema.get("channel_groups", {})
        tokens = group_cfg.get("current", {}).get("name_tokens", ["Current"])
        return [c for c in self.channels
                if any(str(t).lower() in c.lower() for t in tokens)]

    def _detect_channels(self) -> list[str]:
        meta = set(self.schema.get("metadata_columns", []))
        ts_cfg = self.schema.get("timestamp_columns", {})
        timestamp_names = set(ts_cfg.values()) if isinstance(ts_cfg, dict) else set()
        source_col = self.schema.get("source_column", "source_file")
        found: list[str] = []
        group_cfg = self.schema.get("channel_groups", {
            "accel": {"name_tokens": ["Accelerometer"]},
            "current": {"name_tokens": ["Current"]},
        })
        group_tokens = [str(t).lower() for group in group_cfg.values()
                        for t in group.get("name_tokens", [])]
        for name in self.columns:
            if (name in meta or name in timestamp_names or name == source_col
                    or _looks_like_id(name, self.schema)):
                continue
            col = self._sample_df[name]
            if self.layout == "row":
                if len(col) and _cell_length(col.iloc[0]) > 1:
                    found.append(name)
                continue
            if not pd.api.types.is_numeric_dtype(col):
                continue
            if self.layout == "timestamped":
                # Names are the channel declaration in this format. Do not
                # discard a channel merely because its first probe is sparse
                # or constant over the initial 2,048 rows.
                if any(t in name.lower() for t in group_tokens):
                    found.append(name)
                continue
            if col.nunique(dropna=True) > 1 and len(col) > 1:
                found.append(name)
        return found

    def _file_fs(self) -> float:
        sample_df = getattr(self, "_sample_df", None)

        if self.layout == "timestamped":
            accel_ts_col = self.timestamp_columns.get("accel")
            if sample_df is not None and accel_ts_col in sample_df:
                vals = (
                    pd.to_numeric(sample_df[accel_ts_col], errors="coerce")
                    .dropna()
                    .to_numpy()
                )
                if len(vals) > 1:
                    dt = np.diff(vals)
                    dt = dt[np.isfinite(dt) & (dt > 0)]
                    if len(dt):
                        return float(1.0 / np.median(dt))
            elif accel_ts_col and accel_ts_col in self.file_columns:
                pf = self._open_pf()
                if pf.metadata.num_rows > 0:
                    batch = next(
                        pf.iter_batches(batch_size=2_048, columns=[accel_ts_col]),
                        None,
                    )
                    if batch is not None and batch.num_rows > 1:
                        vals = (
                            pd.to_numeric(
                                batch.column(0).to_pylist(), errors="coerce"
                            )
                        )
                        vals_arr = np.asarray(vals, dtype=float)
                        vals_arr = vals_arr[np.isfinite(vals_arr)]
                        if len(vals_arr) > 1:
                            dt = np.diff(vals_arr)
                            dt = dt[np.isfinite(dt) & (dt > 0)]
                            if len(dt):
                                return float(1.0 / np.median(dt))
                    del batch

        fs_col = self.schema.get("fs_column")
        fs_meta_key = self.schema.get("fs_metadata_key")
        default_fs = float(self.schema["default_fs"])

        # 1. Check the initial sample first (only available during __init__)
        if sample_df is not None and len(sample_df) > 0:
            first_row = sample_df.iloc[0]
            meta = self._meta_from_row(first_row)
            if self._has_fs(meta):
                fs = self._fs_from(meta)
                if self.layout == "row":
                    lengths = [len(_to_array(first_row[c])) for c in self.channels]
                    non_empty = [x for x in lengths if x]
                    n_samples = min(non_empty) if non_empty else 0
                    duration_s = float(n_samples / fs) if fs else 0.0
                    if duration_s > 0:
                        return n_samples / duration_s
                return fs

        # 2. Check file-level metadata or read just 1 row of fs_col if configured
        if fs_meta_key and not _is_missing(self._file_meta.get(fs_meta_key)):
            try:
                val = float(self._file_meta[fs_meta_key])
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass

        if fs_col and fs_col in self.file_columns:
            pf = self._open_pf()
            if pf.metadata.num_rows > 0:
                batch = next(pf.iter_batches(batch_size=1, columns=[fs_col]), None)
                if batch is not None and batch.num_rows > 0:
                    raw_val = _as_python(batch.column(0)[0].as_py())
                    if not _is_missing(raw_val):
                        try:
                            val = float(raw_val)
                            if val > 0:
                                return val
                        except (TypeError, ValueError):
                            pass

        return default_fs

    # -- recordings --------------------------------------------------------
    @property
    def n_recordings(self) -> int:
        return len(self.infos())

    def segments(self) -> list[tuple[int, int]]:
        """Row ranges of the individual recordings in a ``samples`` file."""
        if self._segments is not None:
            return self._segments

        pf = self._open_pf()
        n = pf.metadata.num_rows
        if self.layout == "row" or n == 0:
            self._segments = [(i, i + 1) for i in range(n)]
            return self._segments

        if self.layout == "timestamped":
            source_col = self.schema.get("source_column", "source_file")
            ranges = self.source_file_row_indices(source_col=source_col)
            # Preserve contiguous runs even if a source name appears again later.
            self._segments = [r for runs in ranges.values() for r in runs]
            self._segments.sort(key=lambda pair: pair[0])
            return self._segments

        seg_cols = self.schema.get("segment_columns")
        if not seg_cols:
            seg_cols = [c for c in self.columns if c not in self.channels]
        seg_cols = [c for c in seg_cols if c in self.columns]
        if not seg_cols:
            self._segments = [(0, n)]
            return self._segments

        starts_list: list[int] = [0]
        prev_last_row: np.ndarray | None = None
        offset = 0

        for batch in pf.iter_batches(batch_size=50_000, columns=seg_cols):
            if batch.num_rows == 0:
                continue

            cols_codes = [
                pd.factorize(
                    batch.column(c).to_numpy(zero_copy_only=False),
                    use_na_sentinel=False,
                )[0]
                for c in seg_cols
            ]
            batch_codes = np.column_stack(cols_codes)

            if prev_last_row is not None and np.any(batch_codes[0] != prev_last_row):
                starts_list.append(offset)

            if batch_codes.shape[0] > 1:
                local_changes = np.flatnonzero(
                    np.any(batch_codes[1:] != batch_codes[:-1], axis=1)
                ) + 1
                starts_list.extend((offset + local_changes).tolist())

            prev_last_row = batch_codes[-1].copy()
            offset += batch_codes.shape[0]
            del cols_codes, batch_codes, batch

        starts = np.asarray(starts_list, dtype=int)

        if len(starts) > MAX_SEGMENTS:
            self.warnings.append(
                f"the metadata columns change {len(starts):,} times, which looks "
                f"like per-sample variation rather than one block per recording; "
                f"falling back to grouping by identical metadata values"
            )
            all_rows: list[np.ndarray] = []
            for batch in pf.iter_batches(batch_size=50_000, columns=seg_cols):
                if batch.num_rows == 0:
                    continue
                cols_codes = [
                    pd.factorize(
                        batch.column(c).to_numpy(zero_copy_only=False),
                        use_na_sentinel=False,
                    )[0]
                    for c in seg_cols
                ]
                all_rows.append(np.column_stack(cols_codes))
                del cols_codes, batch
            mat = np.vstack(all_rows) if all_rows else np.empty((0, len(seg_cols)), dtype=int)
            del all_rows
            key = np.column_stack(
                [pd.factorize(mat[:, i], use_na_sentinel=False)[0] for i in range(mat.shape[1])]
            )
            _, first = np.unique(key, axis=0, return_index=True)
            starts = np.sort(first)

        ends = np.append(starts[1:], n)
        self._segments = list(zip(starts.tolist(), ends.tolist()))
        return self._segments

    def _meta_from_row(self, row: pd.Series) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        ignored = set(self.timestamp_columns.values()) if hasattr(self, "timestamp_columns") else set()
        ignored.add(self.schema.get("source_column", "source_file"))
        for col in self.columns:
            if col in self.channels or col in ignored or col not in row.index:
                continue
            meta[col] = _as_python(row[col]) if not _is_missing(row[col]) else None
        for key, value in self._file_meta.items():
            meta.setdefault(key, value)
        return meta

    def _row_channels(self, row: pd.Series) -> dict[str, np.ndarray]:
        return {c: _to_array(row[c]) for c in self.channels}

    def _slice_channels_from_df(self, sub: pd.DataFrame) -> dict[str, np.ndarray]:
        return {c: sub[c].to_numpy(dtype=float, copy=True) for c in self.channels}

    def _row_channel_lengths_for_starts(
        self,
        pf: pq.ParquetFile,
        starts: list[int],
    ) -> dict[int, list[int]]:
        """Read per-channel sample lengths at requested row indices via row groups."""
        if not self.channels or not starts:
            return {s: [0] * len(self.channels) for s in starts}

        needed = sorted(set(starts))
        lengths_by_start: dict[int, list[int]] = {}
        rg_targets: dict[int, list[tuple[int, int]]] = {}
        pos = 0
        rg_start = 0

        for rg_idx in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            rg_end = rg_start + rg_rows

            while pos < len(needed) and needed[pos] < rg_end:
                target = needed[pos]
                if target >= rg_start:
                    rg_targets.setdefault(rg_idx, []).append((target, target - rg_start))
                pos += 1

            rg_start = rg_end
            if pos >= len(needed):
                break

        for rg_idx, items in rg_targets.items():
            tbl = pf.read_row_group(rg_idx, columns=self.channels)
            pa_cols = [tbl.column(i) for i in range(tbl.num_columns)]

            for target, local_idx in items:
                row_lengths: list[int] = []
                for col in pa_cols:
                    val = col[local_idx]
                    if not val.is_valid:
                        row_lengths.append(0)
                    elif _is_list_type(val.type):
                        row_lengths.append(len(val))
                    else:
                        py_val = val.as_py()
                        if hasattr(py_val, "__len__") and not isinstance(py_val, (str, bytes)):
                            row_lengths.append(len(py_val))
                        else:
                            row_lengths.append(1 if py_val is not None else 0)
                lengths_by_start[target] = row_lengths

            del pa_cols, tbl

        fallback = [0] * len(self.channels)
        n_ch = len(self.channels)
        for target in needed:
            lengths_by_start.setdefault(target, [0] * n_ch)
        return lengths_by_start

    def infos(self) -> list[RecordingInfo]:
        """Describe every recording in the file (no full arrays are kept)."""
        if self._infos is not None:
            return self._infos

        pf = self._open_pf()
        segs = self.segments()
        if not segs:
            self._infos = []
            return self._infos

        # Build meta_cols from only the columns needed for metadata/labels/variables
        desired_meta = {
            self.schema.get("source_column", "source_file"),
            self.schema.get("defect_column", "defective"),
            *(self.schema.get("variable_columns") or []),
            *(self.schema.get("meta_columns") or []),
        }
        meta_cols = [
            c for c in self.columns
            if c not in self.channels and c in desired_meta
        ]
        # Fallback if schema doesn't declare explicit metadata names
        if not meta_cols:
            meta_cols = [c for c in self.columns if c not in self.channels]
        needed_starts = sorted({start for start, _ in segs})
        meta_by_start: dict[int, dict[str, Any]] = {}

        if meta_cols and needed_starts:
            rg_targets: dict[int, list[tuple[int, int]]] = {}
            pos = 0
            rg_start = 0

            for rg_idx in range(pf.metadata.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                rg_end = rg_start + rg_rows

                while pos < len(needed_starts) and needed_starts[pos] < rg_end:
                    target = needed_starts[pos]
                    if target >= rg_start:
                        rg_targets.setdefault(rg_idx, []).append((target, target - rg_start))
                    pos += 1

                rg_start = rg_end
                if pos >= len(needed_starts):
                    break

            for rg_idx, items in rg_targets.items():
                tbl = pf.read_row_group(rg_idx, columns=meta_cols)
                col_names = tbl.schema.names
                pa_cols = [tbl.column(i) for i in range(len(col_names))]

                for target, local_idx in items:
                    row_dict = {
                        name: pa_cols[col_idx][local_idx].as_py()
                        for col_idx, name in enumerate(col_names)
                    }
                    meta_by_start[target] = self._meta_from_row(pd.Series(row_dict))

                del pa_cols, tbl

        empty_row = pd.Series(dtype=object)
        for target in needed_starts:
            if target not in meta_by_start:
                meta_by_start[target] = self._meta_from_row(empty_row)

        lengths_by_start: dict[int, list[int]] = {}
        if self.layout == "row":
            lengths_by_start = self._row_channel_lengths_for_starts(pf, needed_starts)

        out: list[RecordingInfo] = []
        ts_default_fs = float(self.schema.get("accel_fs", 25000.0))
        for i, (start, end) in enumerate(segs):
            meta = meta_by_start[start]
            if self.layout == "row":
                lengths = lengths_by_start.get(start, [0] * len(self.channels))
            else:
                lengths = [end - start] * len(self.channels)

            non_empty = [x for x in lengths if x]
            n = min(non_empty) if non_empty else (end - start)
            fs = (getattr(self, "fs", None) or ts_default_fs) if self.layout == "timestamped" else self._fs_from(meta)
            out.append(
                RecordingInfo(
                    index=i,
                    defective=_parse_flag(self._defect_raw(meta), self.schema),
                    defective_raw=_as_python(self._defect_raw(meta)),
                    variables=self._variables(meta),
                    n_samples=int(n),
                    duration_s=float(n / fs) if fs else 0.0,
                    layout=self.layout,
                )
            )

        self._infos = out
        return out

    # -- metadata fields ---------------------------------------------------
    def _fs_from(self, meta: dict[str, Any]) -> float:
        for key in (self.schema["fs_column"], self.schema["fs_metadata_key"]):
            if key and not _is_missing(meta.get(key)):
                try:
                    value = float(meta[key])
                except (TypeError, ValueError):
                    value = 0.0
                if value > 0:
                    return value
        return float(self.schema["default_fs"])

    def _has_fs(self, meta: dict[str, Any]) -> bool:
        return self._fs_from(meta) != float(self.schema["default_fs"]) or any(
            key and not _is_missing(meta.get(key))
            for key in (self.schema["fs_column"], self.schema["fs_metadata_key"])
        )

    def _defect_raw(self, meta: dict[str, Any]) -> Any:
        col = self.schema["defect_column"]
        if col and col in meta and not _is_missing(meta.get(col)):
            return meta[col]
        key = self.schema["defect_metadata_key"]
        return meta.get(key) if key else None

    def _variables(self, meta: dict[str, Any]) -> dict[str, Any]:
        skip = {
            self.schema["fs_column"],
            self.schema["fs_metadata_key"],
            self.schema["defect_column"],
            self.schema["defect_metadata_key"],
            self.schema["metadata_json_key"],
        }
        wanted = self.schema.get("variable_columns")
        if wanted is not None:
            return {k: meta[k] for k in wanted if k in meta}
        return {
            k: v
            for k, v in meta.items()
            if k not in skip and k not in self.channels and not _is_missing(v)
        }

    def _finalize_recording(
        self, index: int, channels: dict[str, np.ndarray], meta: dict[str, Any],
        notes: list[str], extra_variables: dict[str, Any] | None = None,
        channel_times: dict[str, np.ndarray] | None = None,
        channel_fs: dict[str, float] | None = None,
        raw_channels: dict[str, np.ndarray] | None = None,
        timestamps: np.ndarray | None = None,
    ) -> Recording:
        accel = self._accelerometer_channels()
        if not accel:
            accel = [c for c in channels if c in channels]
        left, right = default_channels([c for c in accel if c in channels], self.schema)
        defect_raw = _as_python(self._defect_raw(meta))
        defective = _parse_flag(defect_raw, self.schema)
        variables = self._variables(meta)
        if extra_variables:
            variables.update(extra_variables)
        return Recording(
            path=str(self.path), index=index, fs=float((channel_fs or {}).get("accel", self._fs_from(meta))),
            channels=channels, accel_channels=[c for c in accel if c in channels],
            power_channel=self.power_channel if self.power_channel in channels else None,
            defective=defective, defective_raw=defect_raw, variables=variables,
            layout=self.layout, default_left=left, default_right=right,
            warnings=notes, channel_times=channel_times or {},
            channel_fs=channel_fs or {}, raw_channels=raw_channels or {},
            timestamps=timestamps,
        )

    @staticmethod
    def _estimate_fs(times: np.ndarray, fallback: float) -> float:
        if len(times) < 2:
            return float(fallback)
        delta = np.diff(times.astype(float))
        delta = delta[np.isfinite(delta) & (delta > 0)]
        return float(1.0 / np.median(delta)) if len(delta) else float(fallback)

    def _load_timestamped_ranges(
        self, ranges: list[tuple[int, int]], index: int, batch_size: int = 50_000,
        extra_variables: dict[str, Any] | None = None,
    ) -> Recording:
        """Load independent timestamp groups without confusing their row clocks.

        Current samples are sparse on the accelerometer row grid. Their native
        timestamps are selected with the same non-null mask as their values.
        For compatibility with the existing sonifier, each non-accelerometer
        channel is interpolated onto the accelerometer time grid; its native
        samples and times remain available on Recording.raw_channels and
        Recording.channel_times.
        """
        ts_acc_col = self.timestamp_columns["accel"]
        ts_cur_col = self.timestamp_columns["current"]
        columns = [ts_acc_col, ts_cur_col, *self.channels]
        columns = [c for c in dict.fromkeys(columns) if c in self.file_columns]
        pf = self._open_pf()
        acc_t_parts: list[np.ndarray] = []
        cur_t_parts: list[np.ndarray] = []
        values: dict[str, list[np.ndarray]] = {c: [] for c in self.channels}
        for start, end in ranges:
            for _, frame in self._iter_row_range(
                pf, start, end, columns=columns, batch_size=batch_size
            ):
                at = pd.to_numeric(frame[ts_acc_col], errors="coerce").to_numpy(float)
                ct = pd.to_numeric(frame[ts_cur_col], errors="coerce").to_numpy(float)
                acc_t_parts.append(at)
                cur_t_parts.append(ct)
                for c in self.channels:
                    values[c].append(pd.to_numeric(frame[c], errors="coerce").to_numpy(float))
                del frame

        acc_t = np.concatenate(acc_t_parts) if acc_t_parts else np.empty(0)
        cur_t = np.concatenate(cur_t_parts) if cur_t_parts else np.empty(0)
        raw: dict[str, np.ndarray] = {}
        native_times: dict[str, np.ndarray] = {}
        group_cfg = self.schema.get("channel_groups", {})
        accel_tokens = group_cfg.get("accel", {}).get("name_tokens", [self.schema.get("accel_token", "Acel")])
        current_tokens = group_cfg.get("current", {}).get("name_tokens", ["Current"])
        accel_names = [c for c in self.channels if any(str(t).lower() in c.lower() for t in accel_tokens)]
        current_names = [c for c in self.channels if any(str(t).lower() in c.lower() for t in current_tokens)]
        channels: dict[str, np.ndarray] = {}
        channel_fs: dict[str, float] = {}

        accel_fs_default = float(self.schema.get("accel_fs", 25000.0))
        current_fs_default = float(self.schema.get("current_fs", 500.0))
        fallback_fs = getattr(self, "fs", None) or self._file_fs()

        # Each signal is filtered independently; null current rows are not
        # converted to zeros and are never assigned accelerometer timestamps.
        for c in self.channels:
            arr = np.concatenate(values[c]) if values[c] else np.empty(0, dtype=float)
            is_acc = c in accel_names
            is_cur = c in current_names
            t = acc_t if is_acc else cur_t
            mask = np.isfinite(t) & np.isfinite(arr)
            t_native = t[mask]
            v_native = arr[mask]
            if len(t_native):
                order = np.argsort(t_native, kind="stable")
                t_native, v_native = t_native[order], v_native[order]
                # np.interp requires increasing x; collapse duplicate times.
                unique_t, unique_idx = np.unique(t_native, return_index=True)
                t_native, v_native = unique_t, v_native[unique_idx]
            raw[c] = v_native
            native_times[c] = t_native

            if is_acc:
                channel_fs[c] = accel_fs_default
                channels[c] = v_native.copy()
            elif is_cur:
                channel_fs[c] = current_fs_default
                if len(acc_t) and len(t_native) >= 2:
                    target = acc_t[np.isfinite(acc_t)]
                    channels[c] = np.interp(target, t_native, v_native, left=v_native[0], right=v_native[-1])
                elif len(acc_t):
                    channels[c] = np.zeros(int(np.isfinite(acc_t).sum()), dtype=float)
                    notes_msg = f"{c}: fewer than two valid native samples; aligned channel filled with zeros"
                    self.warnings.append(notes_msg)
                else:
                    channels[c] = v_native.copy()
            else:
                channel_fs[c] = self._estimate_fs(t_native, fallback_fs)
                channels[c] = v_native.copy()

        accel_t = acc_t[np.isfinite(acc_t)]
        if not accel_names:
            raise SchemaError("timestamped file has no accelerometer channels matching configured name tokens")
        channel_fs["accel"] = accel_fs_default

        meta_cols = [
            c for c in self.columns
            if c not in self.channels and c not in {ts_acc_col, ts_cur_col}
        ]
        first_start = ranges[0][0]
        meta_row = pd.Series(dtype=object)
        if meta_cols:
            rg_start = 0
            for rg_idx in range(pf.metadata.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                rg_end = rg_start + rg_rows
                if first_start < rg_end:
                    tbl = pf.read_row_group(rg_idx, columns=meta_cols)
                    local_idx = first_start - rg_start
                    row_dict = {
                        name: tbl.column(i)[local_idx].as_py()
                        for i, name in enumerate(tbl.schema.names)
                    }
                    meta_row = pd.Series(row_dict)
                    del tbl
                    break
                rg_start = rg_end

        meta = self._meta_from_row(meta_row)
        source_col = self.schema.get("source_column", "source_file")
        if extra_variables is None and source_col in meta_row.index:
            source_value = _as_python(meta_row[source_col])
            if source_value is not None:
                extra_variables = {source_col: source_value}
        notes = list(self.warnings)
        return self._finalize_recording(
            index=index, channels=channels, meta=meta, notes=notes,
            extra_variables=extra_variables, channel_times=native_times,
            channel_fs=channel_fs, raw_channels=raw, timestamps=accel_t,
        )

    # -- one recording -----------------------------------------------------
    def load(self, index: int = 0) -> Recording:
        """Load recording ``index`` (0-based, as shown in the selector)."""
        segments = self.segments()
        if not segments:
            raise SchemaError(f"{self.path.name}: the file holds no rows")
        if not 0 <= index < len(segments):
            raise IndexError(
                f"{self.path.name}: recording {index} requested but the file holds "
                f"{len(segments)} recording(s) (valid: 0..{len(segments) - 1})"
            )
        notes = list(self.warnings)
        start, end = segments[index]
        if self.layout == "timestamped":
            return self._load_timestamped_ranges([(start, end)], index=index)
        pf = self._open_pf()
        meta_cols = [c for c in self.columns if c not in self.channels]

        if self.layout == "row":
            row_df = self._read_row_range(pf, start, start + 1, columns=self.columns)
            row = row_df.iloc[0]
            channels = self._row_channels(row)
            meta = self._meta_from_row(row)
        else:
            meta_df = self._read_row_range(pf, start, start + 1, columns=meta_cols)
            meta_row = meta_df.iloc[0] if len(meta_df) > 0 else pd.Series(dtype=object)
            meta = self._meta_from_row(meta_row)
            chan_df = self._read_row_range(pf, start, end, columns=self.channels)
            channels = self._slice_channels_from_df(chan_df)

        # ragged channels -> common length
        lengths = {c: len(a) for c, a in channels.items()}
        non_empty = [n for n in lengths.values() if n]
        if non_empty and len(set(non_empty)) > 1:
            n = min(non_empty)
            notes.append(f"channel lengths differ {sorted(set(lengths.values()))}; truncated to {n}")
            channels = {c: a[:n] for c, a in channels.items()}

        for c, a in list(channels.items()):
            bad = ~np.isfinite(a)
            if bad.any():
                notes.append(f"{c}: {int(bad.sum()):,} non-finite sample(s) set to 0")
                channels[c] = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)

        fs = self._fs_from(meta)
        if not self._has_fs(meta):
            notes.append(f"no sample frequency found; assuming {fs:g} Hz")

        defect_raw = _as_python(self._defect_raw(meta))
        defective = _parse_flag(defect_raw, self.schema)
        if defective is None and defect_raw is not None:
            notes.append(
                f"could not interpret the break flag {defect_raw!r} "
                f"(accepted: booleans, 0/1, {self.schema['defect_positive_values'][:4]}...); "
                f"tool status shown as unknown"
            )

        if 0 in lengths.values():
            empty = [c for c, n in lengths.items() if n == 0]
            notes.append(f"channel(s) {empty} hold no samples in this recording")

        return self._finalize_recording(
            index=index,
            channels=channels,
            meta=meta,
            notes=notes,
        )
    
    @staticmethod
    def _get_process_rss_mb() -> float:
        """Return process RSS memory in MiB (current RSS via psutil/Linux proc, or peak on Unix/Windows)."""
        try:
            import psutil  # type: ignore

            return float(psutil.Process().memory_info().rss) / (1024**2)
        except Exception:
            pass

        # Current RSS on Linux via /proc/self/status (VmRSS in kB)
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        kb = float(line.split()[1])
                        return kb / 1024.0
        except OSError:
            pass

        # Fallback via resource.getrusage (note: ru_maxrss is peak RSS)
        try:
            import resource

            rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if sys.platform == "darwin":
                return rss / (1024**2)
            return rss / 1024.0
        except Exception:
            pass

        # Windows stdlib fallback via GetProcessMemoryInfo (WorkingSetSize = current RSS)
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                counters = PROCESS_MEMORY_COUNTERS()
                counters.cb = ctypes.sizeof(counters)
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if ctypes.windll.psapi.GetProcessMemoryInfo(
                    handle, ctypes.byref(counters), counters.cb
                ):
                    return float(counters.WorkingSetSize) / (1024**2)
            except Exception:
                pass

        return float("nan")

    def source_file_row_indices(
        self,
        source_col: str | None = None,
        batch_size: int = 500_000,
        log_every: int = 10,
        verbose: bool = False,
    ) -> dict[str, list[tuple[int, int]]]:
        col_name = source_col or self.schema.get("source_column", "source_file")
        if col_name not in self.file_columns:
            raise SchemaError(
                f"{self.path.name}: source column '{col_name}' not found in {self.file_columns}"
            )

        pf = self._open_pf()
        ranges_by_source: dict[str, list[tuple[int, int]]] = {}
        active_key: str | None = None
        active_start: int = 0
        cursor = 0
        batch_idx = 0

        for batch in pf.iter_batches(batch_size=batch_size, columns=[col_name]):
            n_rows = batch.num_rows
            if n_rows == 0:
                del batch
                continue

            arr = batch.column(0)
            # Cast to string, replace nulls with "<NULL>", and dictionary-encode
            str_arr = pc.fill_null(pc.cast(arr, pa.string(), safe=False), "<NULL>")
            encoded = str_arr.dictionary_encode()

            # Match pd.factorize types/behavior if downstream code expects numpy arrays
            codes = encoded.indices.to_numpy(zero_copy_only=False)
            uniques = encoded.dictionary.to_numpy(zero_copy_only=False)

            # Find indices where adjacent elements within this batch differ
            if len(codes) > 1:
                change_idx = np.flatnonzero(codes[1:] != codes[:-1]) + 1
                run_starts = np.concatenate([[0], change_idx])
                run_ends = np.append(change_idx, n_rows)
            else:
                run_starts = np.array([0], dtype=int)
                run_ends = np.array([n_rows], dtype=int)

            for r_start, r_end in zip(run_starts.tolist(), run_ends.tolist()):
                key = str(uniques[codes[r_start]])
                g_start = cursor + r_start
                g_end = cursor + r_end
                if active_key is None:
                    active_key = key
                    active_start = g_start
                elif key != active_key:
                    ranges_by_source.setdefault(active_key, []).append(
                        (active_start, cursor + r_start)
                    )
                    active_key = key
                    active_start = g_start
                # If key == active_key, extend the current contiguous range
                _ = g_end  # active_start stays at the start of the active run

            cursor += n_rows
            batch_idx += 1
            if verbose and batch_idx % max(1, log_every) == 0:
                print(
                    f"batch {batch_idx:>4} | rows={n_rows:>7,} (cum={cursor:>9,}) | "
                    f"rss={self._get_process_rss_mb():>8.2f} MiB | "
                    f"unique_sources={len(ranges_by_source)}"
                )
            del arr, str_arr, encoded, codes, uniques, batch

        if active_key is not None and cursor > active_start:
            ranges_by_source.setdefault(active_key, []).append((active_start, cursor))

        return ranges_by_source
    
    def source_file_row_indices(
        self,
        source_col: str | None = None,
        batch_size: int = 1_000_000,
        log_every: int = 20,
        verbose: bool = False,
    ) -> dict[str, list[tuple[int, int]]]:
        col_name = source_col or self.schema.get("source_column", "source_file")
        if col_name not in self.file_columns:
            raise SchemaError(
                f"{self.path.name}: source column '{col_name}' not found in {self.file_columns}"
            )

        pf = self._open_pf()
        ranges_by_source: dict[str, list[tuple[int, int]]] = {}
        active_key: str | None = None
        active_start: int = 0
        cursor = 0
        step_idx = 0

        col_idx = pf.schema_arrow.get_field_index(col_name)
        num_rgs = pf.metadata.num_row_groups

        def _consume_run(key: str, g_start: int, g_end: int) -> None:
            nonlocal active_key, active_start
            if g_end <= g_start:
                return
            if active_key is None:
                active_key = key
                active_start = g_start
            elif key != active_key:
                ranges_by_source.setdefault(active_key, []).append(
                    (active_start, g_start)
                )
                active_key = key
                active_start = g_start

        for rg_idx in range(num_rgs):
            rg_meta = pf.metadata.row_group(rg_idx)
            rg_rows = rg_meta.num_rows
            if rg_rows == 0:
                continue

            stats = rg_meta.column(col_idx).statistics if col_idx >= 0 else None

            # Fast path: uniform row group across all rows in this row group
            if (
                stats is not None
                and stats.has_min_max
                and stats.min is not None
                and stats.min == stats.max
            ):
                key = str(stats.min)
                _consume_run(key, cursor, cursor + rg_rows)
                cursor += rg_rows
                step_idx += 1
                if verbose and step_idx % max(1, log_every) == 0:
                    print(
                        f"rg/batch {step_idx:>4} (fast rg={rg_idx}) | rows={rg_rows:>9,} "
                        f"(cum={cursor:>11,}) | unique_sources={len(ranges_by_source)}"
                    )
                continue

            # Mixed or un-stat'd row group: scan only this row group in larger batches
            for batch in pf.iter_batches(
                batch_size=batch_size,
                columns=[col_name],
                row_groups=[rg_idx],
            ):
                n_rows = batch.num_rows
                if n_rows == 0:
                    del batch
                    continue

                arr = batch.column(0)
                str_arr = pc.fill_null(pc.cast(arr, pa.string(), safe=False), "<NULL>")
                encoded = str_arr.dictionary_encode()

                codes = encoded.indices.to_numpy(zero_copy_only=False)
                uniques = encoded.dictionary.to_numpy(zero_copy_only=False)

                if len(codes) > 1:
                    change_idx = np.flatnonzero(codes[1:] != codes[:-1]) + 1
                    run_starts = np.concatenate([[0], change_idx])
                    run_ends = np.append(change_idx, n_rows)
                else:
                    run_starts = np.array([0], dtype=int)
                    run_ends = np.array([n_rows], dtype=int)

                for r_start, r_end in zip(run_starts.tolist(), run_ends.tolist()):
                    key = str(uniques[codes[r_start]])
                    _consume_run(key, cursor + r_start, cursor + r_end)

                cursor += n_rows
                step_idx += 1
                if verbose and step_idx % max(1, log_every) == 0:
                    print(
                        f"rg/batch {step_idx:>4} (rg={rg_idx}) | rows={n_rows:>9,} "
                        f"(cum={cursor:>11,}) | rss={self._get_process_rss_mb():>8.2f} MiB | "
                        f"unique_sources={len(ranges_by_source)}"
                    )
                del arr, str_arr, encoded, codes, uniques, batch

        if active_key is not None and cursor > active_start:
            ranges_by_source.setdefault(active_key, []).append((active_start, cursor))

        return ranges_by_source

    # -- display -----------------------------------------------------------
    def describe(self) -> str:
        n = self.n_recordings
        parts = [
            f"{self.path.name}: layout={self.layout}, {n} recording(s), "
            f"{self.fs:g} Hz",
            f"channels={self.channels}",
            f"power={self.power_channel or 'none (drone -> accelerometer envelope)'}",
            f"default L/R={self.default_left}/{self.default_right}",
        ]
        return " | ".join(parts)


def load_recording(
    path: str | Path, index: int = 0, schema: dict | None = None
) -> Recording:
    """Convenience: open ``path`` and load one recording (row ``index``)."""
    return ParquetSource(path, schema).load(index)


def load_source(path: str | Path, schema: dict | None = None) -> ParquetSource:
    return ParquetSource(path, schema)


def list_parquet_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.parquet"))