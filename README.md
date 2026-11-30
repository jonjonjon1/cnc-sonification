# CNC tool-condition sonification (prototype)

Listen to accelerometer (and spindle-power) recordings from a CNC steel milling
machine. Two accelerometer channels are **audified** (played as raw waveforms,
one per ear); an optional drone is **parameter-mapped** from spindle power, or
from the accelerometer RMS envelope when the file has no wattmeter. A Streamlit
UI lets you play one recording or compare two side by side, choosing the file,
the recording inside it and the two channels for every panel.

Targets Python 3.11 or 3.12 (the `X | Y` type hints need 3.11+).

```
cnc-sonification/
├── app.py                     Streamlit UI (two panels, per-panel channel choice)
├── sonify.py                  command-line renderer
├── make_demo_data.py          creates the synthetic demo parquet files
├── requirements.txt
├── .vscode/launch.json        run configs: CLI and Streamlit, cwd = project
├── cnc_sonify/
│   ├── config.py              >>> SCHEMA: the only place with column names <<<
│   ├── loader.py              channel discovery + recording selection + layouts
│   ├── core.py                audification + drone + mix + WAV export
│   ├── paths.py               project-relative path handling
│   └── synth_data.py          synthetic demo generator (three schema types)
├── data/demo/                 synthetic demo files (already generated)
│   ├── type1_power.parquet          AcelX, AcelY, Vatimetro      (row layout)
│   ├── type2_accelz.parquet         AcelX, AcelY, AcelZ          (samples layout)
│   └── type5_porta_carnero.parquet  Porta*/Carnero* AcelX/Y/Z    (row layout)
└── examples/                  two example renders
    ├── healthy_tool.wav
    └── defective_tool.wav
```

## Run it

```bash
pip install -r requirements.txt

python make_demo_data.py                 # only if data/demo/ is missing
streamlit run app.py                     # UI at http://localhost:8501
```

Command line, no UI:

```bash
# one recording of a file: --row picks it (default 0, always printed)
python sonify.py data/demo/type1_power.parquet --row 1 -o out/defective.wav --speed 4

# choose the channels, and where the drone takes its control signal from
python sonify.py data/demo/type5_porta_carnero.parquet --row 0 \
    --left CarneroAcelZ --right PortaAcelX --drone-source envelope --out-dir out

# several files at once -> one WAV per file/row
python sonify.py data/demo/*.parquet --speed 4 --drone 0.35 --out-dir out
```

| option | meaning |
|---|---|
| `--row N` | which recording of the file to play (0-based, default 0) |
| `--left` / `--right` | any detected accelerometer channel, e.g. `AcelZ`, `PortaAcelX`, `CarneroAcelY` |
| `--speed` | 1 / 2 / 4 / 8, default 4 |
| `--sr` | 44100 or 48000 |
| `--vibration` / `--drone` | layer levels |
| `--drone-source` | `auto` (Vatimetro, else envelope) · `power` · `envelope` · `off` |
| `--drone-engine` | `auto` (STRAUSS, else numpy) · `numpy` · `strauss` |
| `--out` / `--out-dir` | single output / output folder (both default under the project) |
| `--debug` | on a file that cannot be read: print the full traceback as well as the exception type, message and the columns found |

Relative paths are resolved against the current directory first and then
against the project folder, so `data/demo/type1_power.parquet` works from any
working directory. `.vscode/launch.json` ships two configs (one CLI, one
Streamlit with `module: streamlit`, args `run app.py`) that both set
`cwd` to the project folder.

The two renders in `examples/` were made with

```bash
python sonify.py data/demo/type1_power.parquet --row 2 -o examples/healthy_tool.wav --speed 4
python sonify.py data/demo/type1_power.parquet --row 1 -o examples/defective_tool.wav --speed 4
```

(STRAUSS drone, 48 kHz, 4× speed, 5 s each.)

## What the loader accepts

All names live in `cnc_sonify/config.py` → `SCHEMA`; change them there and
nothing else needs touching.

**Channels are detected, not fixed.** Every column that is not a known metadata
column (`d, z, ap, ae, n, f, type, break, sample_freq`) and that holds a time
series is a channel:

* accelerometer channels = any channel whose name contains `Acel`
  (`AcelX/Y/Z`, `PortaAcelX/Y/Z`, `CarneroAcelX/Y/Z`, …)
* the power channel is `Vatimetro` — **optional**
* if the file has no channel at all, the loader raises `SchemaError` listing
  every column it found

The three column sets seen in the real data all load as they are:

```
d, z, ap, ae, n, f, type, break, sample_freq, AcelX, AcelY, Vatimetro
d, z, ap, ae, n, f, type, break, sample_freq, AcelX, AcelY, AcelZ
d, z, ap, ae, n, f, type, break, sample_freq,
    PortaAcelX, PortaAcelY, PortaAcelZ, CarneroAcelX, CarneroAcelY, CarneroAcelZ
```

| what | where it is looked for | if absent |
|---|---|---|
| accelerometer channels | any non-metadata column holding a series, name contains `Acel` | **fatal** — `SchemaError` naming the columns found |
| power channel | column `Vatimetro` | drone switches to the accelerometer RMS envelope |
| sample frequency | column (or metadata key) `sample_freq` | assumes 4096 Hz and warns |
| break / defect flag | column (or metadata key) `break` | status `unknown` |
| cutting variables | `d, z, ap, ae, n, f, type` plus any other scalar column | none shown |

Default left/right channels: `AcelX`/`AcelY` when present, otherwise
`PortaAcelX`/`PortaAcelY`, otherwise the X/Y pair of the first sensor group,
otherwise the first two channels. Every detected accelerometer channel is
selectable in the UI and via `--left` / `--right`, including `AcelZ` and the
`Carnero*` ones.

The `break` flag is read leniently: booleans, `0`/`1`, and strings such as
`"break"`, `"broken"`, `"yes"`, `"no"`, `"ok"`, `"healthy"`, `"worn"`,
case-insensitively (`SCHEMA["defect_positive_values"]` /
`["defect_negative_values"]`). An unrecognised value gives status **unknown**
plus a warning quoting the raw value — it is never silently treated as healthy.

### Two layouts, auto-detected

**1. `row` — one row per recording.** The channel columns hold arrays (parquet
list columns or object columns of numpy arrays); metadata is the scalar columns
of that row. `src.n_recordings == len(table)`.

**2. `samples` — one row per sample.** The channel columns are plain floats.
Metadata is either a constant scalar column (so a file with several recordings
repeats it) or a JSON object in the parquet file-level metadata under
`cnc_metadata`. Recordings are found by splitting the rows wherever the
metadata columns change value (`SCHEMA["segment_columns"]` overrides which
columns are used). A file whose metadata never changes is one recording.

Both are detected automatically; `SCHEMA["layout"] = "row" | "samples"` forces
one, and the loader warns and uses the detected one if they disagree.

### Files saved with a pandas index

A parquet written from a DataFrame with a non-default index (after
`set_index`, a filter, a `concat`, …) carries that index as a physical column —
`__index_level_0__` for an unnamed integer index, otherwise the index's own
name — plus pandas metadata that declares it. Neither is part of the data:

* every index column is dropped before channel or recording detection, so it is
  never a signal channel, a cutting variable or a recording boundary (in the
  `samples` layout a per-row index would otherwise make every row its own
  recording);
* metadata that names an index column which is not in the file (stale metadata)
  is ignored, and a file with no pandas metadata at all reads like any other;
* row order in the file is the sample order — nothing is sorted or re-indexed.

When this happens the loader says so in its warnings, e.g. *"ignoring the pandas
index column(s) `__index_level_0__` …"*.

If a file still cannot be read, `ParquetSource` raises `ParquetReadError`
carrying the exception type, its message, every column found in the file and the
formatted traceback. The UI shows all of that (traceback behind an expander, with
column names in code formatting so the double underscores survive copy-paste);
`sonify.py` prints the same and adds the traceback with `--debug`.

## Signal path

* **left / right channel → audification.** DC removed, then resampled with
  `scipy.signal.resample_poly` from the machine's 4096 Hz to the output rate
  (44.1/48 kHz) while applying the speed factor, so pitch rises and duration
  falls together. Both channels share one peak normalisation, keeping the
  stereo balance. Output is never written at 4096 Hz — players reject it.
* **drone control.** From `Vatimetro` (smoothed 50 ms in machine time,
  resampled with the same ratio, mapped to 0–1 between its own 5th and 95th
  percentiles), or — when the file has no Vatimetro — from the **windowed RMS
  envelope of the two selected channels** (50 ms window). Both the UI caption
  and the CLI output say which one is in use; the envelope is never presented
  as power. `--drone-source off` removes the layer.
* **drone.** Pitch (0–24 semitones above C2 ≈ 65.4 Hz) follows the control
  curve; in the numpy engine its brightness and level do too. Built at the
  output rate over the same duration as the audified channels, so the layers
  stay aligned at every speed factor.
* **mix.** `gain_vibration` × audio + `gain_drone` × drone, then peak-normalised
  to 0.95 and written as 16-bit PCM WAV.

## STRAUSS (optional drone layer)

`pip install strauss` (tested with 1.0.3) enables the higher-quality drone.
`--drone-engine auto` uses it when importable and falls back to the numpy
oscillator otherwise, saying so in the console / UI. Three STRAUSS 1.0.3
quirks are worked around in `core.drone_strauss`:

1. `Sonification.render()` needs a `pitch` entry in the source mapping even when
   only `pitch_shift` evolves — one fixed value is supplied.
2. `time_evo` is interpolated against the *fraction* of the note (0–1), not
   seconds. Passing seconds silently squashes the whole sweep into the first
   fraction of the sound — a real trap, since it still renders without error.
3. Noise presets (`windy`) have no definite pitch, so `pitch_mapper` (a
   triangle oscillator with a 0–36 semitone range) is used instead.

## Demo data

`python make_demo_data.py` writes one file per real schema type into
`data/demo/`, each with **3 recordings** (healthy / broken / healthy at other
parameters) of **20 s at 4096 Hz**:

| file | channels | layout | `break` encoding |
|---|---|---|---|
| `type1_power.parquet` | AcelX, AcelY, Vatimetro | row | boolean |
| `type2_accelz.parquet` | AcelX, AcelY, AcelZ | samples | 0 / 1 |
| `type5_porta_carnero.parquet` | Porta\*/Carnero\* AcelX/Y/Z | row | `"ok"` / `"break"` |

The defect signature is physical: regenerative chatter just under 4× the
tooth-passing frequency with rotation-spaced sidebands, more and stronger
harmonics, more broadband noise, a spindle-speed wobble, and a higher spindle
power draw. `type` holds `slot`/`shoulder` as an arbitrary categorical column.

## Assumptions about the real data

These are the points the code cannot verify without a real file:

* **One recording per row (most likely) or one row per sample.** Both are
  handled, but in the `samples` layout a new recording is only detected where
  the metadata columns change value. Two consecutive recordings with *identical*
  cutting variables and the same `break` value would be merged; if your files
  have a recording-id column, put its name in `SCHEMA["segment_columns"]`.
* **`break` encoding.** bool / 0-1 / the strings listed above are accepted; an
  unseen encoding shows status `unknown` with the raw value quoted rather than
  guessing.
* **Sample frequency 4096 Hz** is taken from `sample_freq`, with the column
  missing it falls back to 4096 Hz and warns.
* **`Vatimetro` is the only power channel**, and its unit is unknown — the drone
  maps it *relatively*, between each file's own 5th and 95th percentile, so two
  files with different absolute power land in the same pitch range. This
  favours timbral comparison over absolute load comparison.
* **`d, z, ap, ae, n, f, type` are treated as opaque cutting variables** for
  display only; nothing in the audio depends on their units.
* Files are loaded whole into memory; a few hundred thousand samples per
  recording is the intended scale.
* Audification is deliberately unprocessed: no filter, no AGC beyond the
  one-off peak normalisation. What you hear is the acceleration trace, sped up.
