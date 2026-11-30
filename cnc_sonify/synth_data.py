"""Synthetic demo data for the three real parquet schemas.

The defect signature is deliberately physical rather than decorative:

* chatter — an unstable vibration a little under 4x the tooth-passing
  frequency, with sidebands spaced by the rotation frequency, amplitude
  modulated slowly (regenerative chatter);
* more and stronger harmonics of the tooth-passing frequency;
* more broadband noise;
* a small spindle-speed wobble, which smears the harmonics;
* more spindle power, with larger low-frequency swings.

Three demo files mirror the three column sets seen in the real data, each with
several recordings and a mix of healthy and broken tools:

===============  ===========================================================
type1_power      AcelX, AcelY, Vatimetro          - row layout, bool flag
type2_accelz     AcelX, AcelY, AcelZ              - samples layout, 0/1 flag
type5_porta...   PortaAcelX/Y/Z, CarneroAcelX/Y/Z - row layout, "ok"/"break"
===============  ===========================================================

Both physical layouts are therefore covered by the shipped demo data, and the
three value encodings of the ``break`` column are exercised too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .paths import project_path

FS = 4096.0
DURATION_S = 20.0

META_ORDER = ["d", "z", "ap", "ae", "n", "f", "type", "break", "sample_freq"]

CHANNELS = {
    "type1": ["AcelX", "AcelY", "Vatimetro"],
    "type2": ["AcelX", "AcelY", "AcelZ"],
    "type5": ["PortaAcelX", "PortaAcelY", "PortaAcelZ",
              "CarneroAcelX", "CarneroAcelY", "CarneroAcelZ"],
}


@dataclass(frozen=True)
class DemoFile:
    stem: str
    kind: str
    layout: str
    flag_style: str      # "bool" | "int" | "str"


DEMO_FILES = [
    DemoFile("type1_power", "type1", "row", "bool"),
    DemoFile("type2_accelz", "type2", "samples", "int"),
    DemoFile("type5_porta_carnero", "type5", "row", "str"),
]

# three recordings per file: healthy / broken / healthy at other parameters
RECORDINGS = [
    {"d": 12.0, "z": 4, "ap": 1.2, "ae": 8.0, "n": 3000, "f": 450,
     "type": "slot", "defective": False},
    {"d": 12.0, "z": 4, "ap": 2.0, "ae": 8.0, "n": 3000, "f": 450,
     "type": "slot", "defective": True},
    {"d": 10.0, "z": 3, "ap": 1.0, "ae": 6.0, "n": 3600, "f": 540,
     "type": "shoulder", "defective": False},
]


# --------------------------------------------------------------------------
# signal model
# --------------------------------------------------------------------------
def _vibration(fs: float, duration_s: float, rpm: float, flutes: int,
               ap: float, ae: float, defective: bool, seed: int):
    """(t, x, y, z, power) for one recording; power is None when not modelled."""
    rng = np.random.default_rng(seed)
    n = int(round(fs * duration_s))
    t = np.arange(n) / fs

    rot = rpm / 60.0                      # 50 Hz at 3000 rpm
    tooth = rot * flutes                  # tooth-passing frequency
    load_mod = 1.0 + 0.05 * np.sin(2.0 * np.pi * 0.4 * t)
    depth = 0.6 + 0.4 * (ap / 2.0)        # deeper cut -> stronger harmonics

    wobble = (1.2 if defective else 0.05) * np.sin(2.0 * np.pi * 0.25 * t)
    phase_rot = 2.0 * np.pi * rot * t + wobble

    x = 0.15 * np.sin(2.0 * np.pi * rot * t)
    y = 0.12 * np.sin(2.0 * np.pi * rot * t + 1.1)
    z = 0.10 * np.sin(2.0 * np.pi * rot * t + 2.4)

    n_harm = 10 if defective else 6
    for k in range(1, n_harm + 1):
        base = (0.85 / k ** 0.8) if defective else (0.45 / k)
        base *= depth
        x += base * load_mod * np.sin(k * phase_rot + 0.4 * k)
        y += 0.85 * base * load_mod * np.sin(k * phase_rot + 0.9 * k + 0.7)
        z += 0.55 * base * load_mod * np.sin(k * phase_rot + 1.4 * k + 1.3)

    # structural resonances, one per axis
    x += 0.035 * np.sin(2.0 * np.pi * 1180.0 * t + 0.3)
    y += 0.030 * np.sin(2.0 * np.pi * 1520.0 * t + 1.9)
    z += 0.028 * np.sin(2.0 * np.pi * 720.0 * t + 0.8)

    if defective:
        # regenerative chatter: carrier + sidebands at +/- rotation frequency
        chatter = 3.9 * tooth
        am = 0.6 + 0.4 * np.sin(2.0 * np.pi * 0.35 * t)
        for i, offset in enumerate((-1.0, 0.0, 1.0)):
            amp = (0.30 if offset == 0.0 else 0.16) * depth
            x += amp * am * np.sin(2.0 * np.pi * (chatter + offset * rot) * t + 0.5 * i)
            y += 0.9 * amp * am * np.sin(2.0 * np.pi * (chatter + offset * rot) * t + 1.3 * i)
            z += 0.6 * amp * am * np.sin(2.0 * np.pi * (chatter + offset * rot) * t + 2.1 * i)

    noise = 0.05 if not defective else 0.13
    x += noise * rng.standard_normal(n)
    y += noise * rng.standard_normal(n)
    z += 0.8 * noise * rng.standard_normal(n)

    # gravity / sensor offset, removed by the audification step
    x += 0.35
    y -= 0.20
    z += 9.40

    # ---- wattmeter (spindle power) ---------------------------------------
    mrr = (ap * ae * 450.0) / (2.0 * 8.0 * 450.0)      # material removal relative
    base_p = 1.15 * mrr + (0.40 if defective else 0.0)
    power = (base_p
             + 0.10 * np.sin(2.0 * np.pi * 0.05 * t)
             + 0.04 * np.sin(2.0 * np.pi * 0.31 * t))
    if defective:
        power += (0.22 * np.sin(2.0 * np.pi * 0.05 * t)
                  + 0.08 * np.sin(2.0 * np.pi * 0.31 * t)
                  + 0.05 * np.sin(2.0 * np.pi * 0.9 * t)
                  + 0.04 * rng.standard_normal(n))
    else:
        power += 0.02 * rng.standard_normal(n)

    return (t,
            x.astype(np.float32), y.astype(np.float32), z.astype(np.float32),
            power.astype(np.float32))


def make_recording(kind: str, rec: dict, fs: float = FS,
                   duration_s: float = DURATION_S, seed: int = 0) -> dict:
    """All channels of one recording, keyed by the real column names."""
    _, x, y, z, power = _vibration(fs, duration_s, float(rec["n"]),
                                   int(rec["z"]), float(rec["ap"]), float(rec["ae"]),
                                   bool(rec["defective"]), seed)
    if kind == "type1":
        return {"AcelX": x, "AcelY": y, "Vatimetro": power}
    if kind == "type2":
        return {"AcelX": x, "AcelY": y, "AcelZ": z}
    # type5: spindle housing (Porta) sees less, tool holder (Carnero) more
    return {
        "PortaAcelX": (0.55 * x + 0.08 * y).astype(np.float32),
        "PortaAcelY": (0.55 * y - 0.05 * x).astype(np.float32),
        "PortaAcelZ": (0.45 * z).astype(np.float32),
        "CarneroAcelX": (1.00 * x + 0.12 * z).astype(np.float32),
        "CarneroAcelY": (0.95 * y).astype(np.float32),
        "CarneroAcelZ": (0.85 * z + 0.10 * y).astype(np.float32),
    }


def _flag_value(defective: bool, style: str):
    if style == "bool":
        return bool(defective)
    if style == "int":
        return int(defective)
    return "break" if defective else "ok"


# --------------------------------------------------------------------------
# writers
# --------------------------------------------------------------------------
def write_row_layout(path: Path, recordings: list[dict], channels: dict[str, list],
                     flag_style: str, fs: float) -> None:
    """One row per recording; the channel columns are list-typed."""
    columns: dict[str, pa.Array] = {}
    for name in META_ORDER:
        if name == "sample_freq":
            columns[name] = pa.array([fs] * len(recordings), type=pa.float32())
        elif name == "break":
            columns[name] = pa.array([_flag_value(r["defective"], flag_style)
                                      for r in recordings])
        elif name in ("z", "n"):
            columns[name] = pa.array([r[name] for r in recordings], type=pa.int32())
        elif name == "type":
            columns[name] = pa.array([r["type"] for r in recordings], type=pa.string())
        else:
            columns[name] = pa.array([float(r[name]) for r in recordings], type=pa.float32())

    for name, arrays in channels.items():
        columns[name] = pa.array([a.tolist() for a in arrays], type=pa.list_(pa.float32()))

    table = pa.table({k: columns[k] for k in
                      [c for c in META_ORDER if c in columns] + list(channels)})
    pq.write_table(table, path, compression="snappy")


def write_samples_layout(path: Path, recordings: list[dict],
                         channels: dict[str, list], flag_style: str,
                         fs: float) -> None:
    """One row per sample; metadata columns repeat for every row of a recording."""
    counts = [len(next(iter(channels.values()))[i]) for i in range(len(recordings))]
    columns: dict[str, pa.Array] = {}

    for name in META_ORDER:
        if name == "sample_freq":
            values = np.full(sum(counts), fs, dtype=np.float32)
        elif name == "break":
            values = np.repeat(np.array([_flag_value(r["defective"], flag_style)
                                         for r in recordings], dtype=np.int64), counts)
        elif name in ("z", "n"):
            values = np.repeat(np.array([r[name] for r in recordings], dtype=np.int32), counts)
        elif name == "type":
            values = np.repeat(np.array([r["type"] for r in recordings], dtype=object), counts)
        else:
            values = np.repeat(np.array([float(r[name]) for r in recordings],
                                        dtype=np.float32), counts)
        columns[name] = pa.array(values)

    for name, arrays in channels.items():
        columns[name] = pa.array(np.concatenate(arrays).astype(np.float32))

    pq.write_table(pa.table(columns), path, compression="snappy")


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def generate_demo_set(out_dir: str | Path | None = None, fs: float = FS,
                      duration_s: float = DURATION_S,
                      seed: int = 7) -> dict[str, Path]:
    """Write one demo parquet per real schema type; returns {stem: path}."""
    out_dir = Path(out_dir) if out_dir is not None else project_path("data", "demo")
    out_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, Path] = {}
    for file_index, spec in enumerate(DEMO_FILES):
        recordings = []
        channels: dict[str, list] = {c: [] for c in CHANNELS[spec.kind]}
        for i, rec in enumerate(RECORDINGS):
            sig = make_recording(spec.kind, rec, fs, duration_s,
                                 seed=seed + 1000 * file_index + 17 * i)
            for name, arr in sig.items():
                channels[name].append(arr)
            recordings.append(rec)

        path = out_dir / f"{spec.stem}.parquet"
        if spec.layout == "row":
            write_row_layout(path, recordings, channels, spec.flag_style, fs)
        else:
            write_samples_layout(path, recordings, channels, spec.flag_style, fs)
        files[spec.stem] = path
    return files


def main() -> None:
    import argparse

    from .paths import resolve_output

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=None,
                    help="default: <project>/data/demo")
    ap.add_argument("--fs", type=float, default=FS)
    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    out_dir = resolve_output(args.out_dir) if args.out_dir else None
    files = generate_demo_set(out_dir, args.fs, args.duration, args.seed)
    for name, path in files.items():
        print(f"{name}: {path}  ({path.stat().st_size / 1e6:.2f} MB, "
              f"{len(RECORDINGS)} recordings, {args.duration:g} s each @ {args.fs:g} Hz)")


if __name__ == "__main__":
    main()




