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

import json
import re
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import SCHEMA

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


def _looks_like_id(name: str, schema: dict = SCHEMA) -> bool:
    low = name.strip().lower()
    for token in schema.get("id_name_tokens", []):
        if low == token or low.endswith("_" + token) or low.startswith(token + "_") \
                or f"_{token}_" in low:
            return True
    return False


def _parse_flag(value: Any, schema: dict = SCHEMA) -> bool | None:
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


def _file_metadata(pf: pq.ParquetFile, schema: dict = SCHEMA) -> dict[str, Any]:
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


def default_channels(accel: list[str], schema: dict = SCHEMA) -> tuple[str, str]:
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

    def __init__(self, path: str | Path, schema: dict | None = None):
        self.path = Path(path)
        self.schema = schema or SCHEMA
        self.warnings: list[str] = []
        self._infos: list[RecordingInfo] | None = None
        self._segments: list[tuple[int, int]] | None = None

        pf: pq.ParquetFile | None = None
        try:
            pf = pq.ParquetFile(str(self.path))
            self._file_meta = _file_metadata(pf, self.schema)
            self._df, self.index_columns = _read_frame(pf.read())
        except FileNotFoundError:
            raise
        except Exception as exc:  # noqa: BLE001 - every read failure is reported alike
            columns = list(pf.schema_arrow.names) if pf is not None else []
            raise ParquetReadError(self.path, exc, columns) from exc

        # Column names as stored in the file, and the data columns actually used
        # (index columns removed; they are not signals, variables or boundaries).
        self.file_columns = list(pf.schema_arrow.names)
        self.columns = list(self._df.columns)
        if self.index_columns:
            listed = ", ".join(f"`{c}`" for c in self.index_columns)
            self.warnings.append(
                f"ignoring the pandas index column(s) {listed}: an index is not a "
                f"signal; the row order in the file is the sample order"
            )

        list_types = {f.name for f in pf.schema_arrow
                      if _is_list_type(f.type) and f.name in self._df.columns}
        self.layout = self._detect_layout(list_types)
        self.channels = self._detect_channels()
        token = self.schema.get("accel_token", "Acel").lower()
        accel = [c for c in self.channels if token in c.lower()]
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
        if power_col and self.power_channel is None and power_col in self.columns \
                and power_col not in self.schema["metadata_columns"]:
            self.warnings.append(
                f"column '{power_col}' does not hold a usable time series; "
                f"the drone will use the accelerometer envelope instead"
            )

        self.default_left, self.default_right = default_channels(accel, self.schema)
        self.fs = self._file_fs()

    # -- detection ---------------------------------------------------------
    def _detect_layout(self, list_types: set[str]) -> str:
        meta = set(self.schema["metadata_columns"])
        has_arrays = False
        for name in self.columns:
            if name in meta:
                continue
            if name in list_types and _cell_length(self._df[name].iloc[0]) > 1:
                has_arrays = True
                break
        detected = "row" if has_arrays else "samples"

        forced = self.schema.get("layout", "auto")
        if forced in ("row", "samples") and forced != detected:
            self.warnings.append(
                f"SCHEMA['layout'] says '{forced}' but the file looks like the "
                f"'{detected}' layout; using '{detected}'"
            )
            return detected
        if forced not in ("row", "samples", "auto"):
            raise SchemaError(f"Unknown layout '{forced}' (use 'auto', 'row' or 'samples')")
        return detected

    def _detect_channels(self) -> list[str]:
        meta = set(self.schema["metadata_columns"])
        found: list[str] = []
        for name in self.columns:
            if name in meta or _looks_like_id(name, self.schema):
                continue
            col = self._df[name]
            if self.layout == "row":
                if _cell_length(col.iloc[0]) > 1:
                    found.append(name)
                elif not _is_missing(col.iloc[0]):
                    self.warnings.append(
                        f"column '{name}' holds one scalar per recording; "
                        f"treated as metadata, not as a channel"
                    )
            else:
                if not pd.api.types.is_numeric_dtype(col):
                    self.warnings.append(
                        f"column '{name}' is not numeric; treated as metadata, not as a channel"
                    )
                    continue
                if col.nunique(dropna=True) > 1 and len(col) > 1:
                    found.append(name)
                elif len(col) > 1:
                    self.warnings.append(
                        f"column '{name}' is constant; treated as metadata, not as a channel"
                    )
        return found

    def _file_fs(self) -> float:
        info = self.infos()
        if not info:
            return float(self.schema["default_fs"])
        first = info[0]
        if first.duration_s > 0:
            return first.n_samples / first.duration_s
        return float(self.schema["default_fs"])

    # -- recordings --------------------------------------------------------
    @property
    def n_recordings(self) -> int:
        return len(self.infos())

    def segments(self) -> list[tuple[int, int]]:
        """Row ranges of the individual recordings in a ``samples`` file."""
        if self._segments is not None:
            return self._segments
        n = len(self._df)
        if self.layout == "row" or n == 0:
            self._segments = [(i, i + 1) for i in range(n)]
            return self._segments

        seg_cols = self.schema.get("segment_columns")
        if not seg_cols:
            seg_cols = [c for c in self.columns if c not in self.channels]
        codes = []
        for c in seg_cols:
            code, _ = pd.factorize(self._df[c].to_numpy(), use_na_sentinel=False)
            codes.append(code)
        if not codes:
            self._segments = [(0, n)]
            return self._segments

        mat = np.column_stack(codes)
        change = np.any(mat[1:] != mat[:-1], axis=1)
        starts = np.concatenate([[0], np.flatnonzero(change) + 1]).astype(int)

        if len(starts) > MAX_SEGMENTS:
            self.warnings.append(
                f"the metadata columns change {len(starts):,} times, which looks "
                f"like per-sample variation rather than one block per recording; "
                f"falling back to grouping by identical metadata values"
            )
            key = np.column_stack([pd.factorize(mat[i], use_na_sentinel=False)[0]
                                   for i in range(mat.shape[1])])
            _, first = np.unique(key, axis=0, return_index=True)
            starts = np.sort(first)

        ends = np.append(starts[1:], n)
        self._segments = list(zip(starts.tolist(), ends.tolist()))
        return self._segments

    def _meta_from_row(self, row: pd.Series) -> dict[str, Any]:
        meta: dict[str, Any] = {}
        for col in self.columns:
            if col in self.channels:
                continue
            meta[col] = _as_python(row[col]) if not _is_missing(row[col]) else None
        for key, value in self._file_meta.items():
            meta.setdefault(key, value)
        return meta

    def _row_channels(self, row: pd.Series) -> dict[str, np.ndarray]:
        return {c: _to_array(row[c]) for c in self.channels}

    def _slice_channels(self, start: int, end: int) -> dict[str, np.ndarray]:
        sub = self._df.iloc[start:end]
        return {c: sub[c].to_numpy(dtype=float, copy=True) for c in self.channels}

    def infos(self) -> list[RecordingInfo]:
        """Describe every recording in the file (no full arrays are kept)."""
        if self._infos is not None:
            return self._infos

        out: list[RecordingInfo] = []
        for i, (start, end) in enumerate(self.segments()):
            if self.layout == "row":
                row = self._df.iloc[start]
                meta = self._meta_from_row(row)
                lengths = [len(_to_array(row[c])) for c in self.channels]
            else:
                meta = self._meta_from_row(self._df.iloc[start])
                lengths = [end - start] * len(self.channels)
            non_empty = [x for x in lengths if x]
            n = min(non_empty) if non_empty else (end - start)
            fs = self._fs_from(meta)
            out.append(RecordingInfo(
                index=i,
                defective=_parse_flag(self._defect_raw(meta), self.schema),
                defective_raw=_as_python(self._defect_raw(meta)),
                variables=self._variables(meta),
                n_samples=int(n),
                duration_s=float(n / fs) if fs else 0.0,
                layout=self.layout,
            ))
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
        skip = {self.schema["fs_column"], self.schema["fs_metadata_key"],
                self.schema["defect_column"], self.schema["defect_metadata_key"],
                self.schema["metadata_json_key"]}
        wanted = self.schema.get("variable_columns")
        if wanted is not None:
            return {k: meta[k] for k in wanted if k in meta}
        return {k: v for k, v in meta.items()
                if k not in skip and k not in self.channels and not _is_missing(v)}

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
        if self.layout == "row":
            row = self._df.iloc[start]
            channels = self._row_channels(row)
            meta = self._meta_from_row(row)
        else:
            meta = self._meta_from_row(self._df.iloc[start])
            channels = self._slice_channels(start, end)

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

        return Recording(
            path=str(self.path),
            index=index,
            fs=fs,
            channels=channels,
            accel_channels=list(self.accel_channels),
            power_channel=self.power_channel,
            defective=defective,
            defective_raw=defect_raw,
            variables=self._variables(meta),
            layout=self.layout,
            default_left=self.default_left,
            default_right=self.default_right,
            warnings=notes,
        )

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


def load_recording(path: str | Path, index: int = 0,
                   schema: dict | None = None) -> Recording:
    """Convenience: open ``path`` and load one recording (row ``index``)."""
    return ParquetSource(path, schema).load(index)


def load_source(path: str | Path, schema: dict | None = None) -> ParquetSource:
    return ParquetSource(path, schema)


def list_parquet_files(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(folder.glob("*.parquet"))
