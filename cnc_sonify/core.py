"""Sonification core: audification + drone + mix + WAV export.

Usable from a script (no Streamlit import here)::

    from cnc_sonify.loader import ParquetSource
    from cnc_sonify.core import SonifySettings, sonify_recording, write_wav

    src = ParquetSource("data/demo/type1_power.parquet")
    rec = src.load(0)
    res = sonify_recording(rec, SonifySettings(speed=4.0))
    write_wav("out/type1_row0.wav", res)

Signal path
-----------
left/right channels -> audification. DC removed, resampled from the machine's
                       4096 Hz to the output rate with a speed-up factor, so
                       playing the file is the accelerometer trace itself, just
                       faster and therefore higher pitched. Either channel may
                       be any detected accelerometer column (AcelZ, PortaAcelX,
                       CarneroAcelY, ...).

drone control      -> parameter mapping, from one of
                       * ``Vatimetro``       spindle power (preferred),
                       * RMS envelope        windowed RMS of the two selected
                                             accelerometer channels, used when
                                             the file has no Vatimetro,
                       * off                 no drone at all.
                     The control curve drives the drone pitch (and, in the
                     numpy engine, its brightness and level). Built with
                     STRAUSS when it is installed, otherwise with a plain numpy
                     oscillator — identical control signal, so the drone stays
                     time-aligned at any speed factor.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .config import AUDIO_DEFAULTS
from .loader import Recording

# STRAUSS preset used for the drone layer (see presets/synth/*.yml).
# 'pitch_mapper' is a triangle oscillator designed for pitch_shift mapping;
# noise-based presets such as 'windy' have no definite pitch.
STRAUSS_PRESET = "pitch_mapper"
STRAUSS_NOTE = "C2"

DRONE_SOURCES = ("auto", "power", "envelope", "off")


@dataclass
class SonifySettings:
    out_sr: int = AUDIO_DEFAULTS["out_sr"]
    speed: float = AUDIO_DEFAULTS["speed"]
    gain_vibration: float = AUDIO_DEFAULTS["gain_vibration"]
    gain_drone: float = AUDIO_DEFAULTS["gain_drone"]
    drone_source: str = AUDIO_DEFAULTS["drone_source"]  # auto | power | envelope | off
    drone_engine: str = AUDIO_DEFAULTS["drone_engine"]  # auto | numpy | strauss
    drone_base_hz: float = AUDIO_DEFAULTS["drone_base_hz"]
    drone_span_semitones: float = AUDIO_DEFAULTS["drone_span_semitones"]
    envelope_window_s: float = AUDIO_DEFAULTS["envelope_window_s"]
    peak: float = AUDIO_DEFAULTS["peak"]
    left: str | None = None   # channel name; None -> the recording's default
    right: str | None = None


@dataclass
class SonifyResult:
    audio: np.ndarray          # shape (n, 2), float32, peak-normalised
    sr: int
    speed: float
    duration_s: float
    source_duration_s: float
    drone_engine: str          # engine actually used ("off" when no drone)
    drone_source: str          # "power" | "envelope" | "off"
    drone_label: str           # human-readable description of the control signal
    left: str
    right: str
    notes: list[str] = field(default_factory=list)


@dataclass
class DroneResult:
    audio: np.ndarray          # shape (n, 2), roughly -1..1
    engine: str
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _poly_ratio(fs_in: float, fs_out: float, speed: float) -> tuple[int, int]:
    """Integer up/down factors for resample_poly for one speed factor."""
    if speed <= 0:
        raise ValueError("speed must be positive")
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError("sample rates must be positive")
    frac = Fraction(fs_out / (speed * fs_in)).limit_denominator(2048)
    return max(1, frac.numerator), max(1, frac.denominator)


def _fit_length(a: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad an array along axis 0 to exactly n samples."""
    if len(a) == n:
        return a
    if len(a) > n:
        return a[:n]
    pad = np.zeros((n - len(a),) + a.shape[1:], dtype=a.dtype)
    return np.concatenate([a, pad], axis=0)


def _moving_average(a: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win))
    if win <= 1 or a.size == 0:
        return a

    arr = np.asarray(a, dtype=np.float64)
    n = arr.size
    win = min(win, n)

    # Pad at both ends to match mode="same" centering
    left_pad = win // 2
    right_pad = win - 1 - left_pad
    padded = np.pad(arr, (left_pad, right_pad), mode="edge")

    csum = np.empty(padded.size + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])

    out = (csum[win:] - csum[:-win]) / float(win)
    return out.astype(a.dtype, copy=False) if np.iscomplexobj(a) is False else out


def _normalise_control(p: np.ndarray, fs_out: int,
                       smooth_s: float = 0.25) -> np.ndarray:
    """5th-95th percentile -> 0..1, then smoothed at the audio rate."""
    if p.size == 0:
        return np.zeros(0)
    lo, hi = np.percentile(p, [5, 95])
    if hi - lo < 1e-12:
        ctrl = np.full_like(p, 0.5, dtype=np.float64)
    else:
        ctrl = np.clip((p - lo) / (hi - lo), 0.0, 1.0)
    ctrl = np.clip(ctrl, 0.0, 1.0)
    # audio-rate smoothing so the pitch glides instead of stepping
    print("[_normalise_control] STARTING MOVING AVERAGE")
    return np.clip(_moving_average(ctrl, max(3, int(smooth_s * fs_out))), 0.0, 1.0)


# --------------------------------------------------------------------------
# layer 1: audification of the two selected channels
# --------------------------------------------------------------------------
MAX_AUDIFY_STEREO_FLOATS = 250_000_000  # ~1.86 GiB in float64; ~0.93 GiB in float32

def audify(left: np.ndarray, right: np.ndarray, fs_in: float, fs_out: int,
           speed: float) -> np.ndarray:
    """left -> L, right -> R; DC removed, resampled, joint peak norm."""
    n = min(len(left), len(right))
    if n == 0:
        raise ValueError("the selected channels hold no samples")

    up, down = _poly_ratio(fs_in, fs_out, speed)
    expected_out_samples = (n * up + down - 1) // down
    if expected_out_samples * 2 > MAX_AUDIFY_STEREO_FLOATS:
        est_gib = (expected_out_samples * 2 * 8) / (1024 ** 3)
        raise MemoryError(
            f"audify output would require ~{est_gib:.1f} GiB for {expected_out_samples:,} "
            f"stereo samples (n={n:,}, fs_in={fs_in:g} Hz, fs_out={fs_out} Hz, speed={speed:g}). "
            f"Increase 'speed' or slice a shorter segment."
        )
    stereo = np.column_stack([left[:n], right[:n]]).astype(np.float64)
    stereo -= stereo.mean(axis=0, keepdims=True)          # remove DC / gravity offset

    out = resample_poly(stereo, up, down, axis=0)
    del stereo

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0:
        out *= 0.9 / peak                                   # joint normalisation: keeps the L/R balance
    return out


# --------------------------------------------------------------------------
# layer 2: control signal -> drone
# --------------------------------------------------------------------------
def power_control(power: np.ndarray, fs_in: float, fs_out: int, speed: float,
                  smooth_s: float = 0.25) -> np.ndarray:
    """Smoothed, resampled power mapped to 0..1 at the output sample rate.

    Smoothing happens in machine time before resampling, so the control curve
    is the same shape at 1x and 8x and therefore stays aligned with the
    audified channels at any speed factor.
    """
    p = np.asarray(power, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return np.zeros(0)

    p = _moving_average(p - p.mean(), max(1, int(0.05 * fs_in)))   # 50 ms

    up, down = _poly_ratio(fs_in, fs_out, speed)
    p = resample_poly(p, up, down)
    return _normalise_control(p, fs_out, smooth_s)


def envelope_control(signals: list[np.ndarray], fs_in: float, fs_out: int,
                     speed: float, window_s: float = 0.05,
                     smooth_s: float = 0.25) -> np.ndarray:
    """Windowed RMS envelope of the accelerometer channels, mapped to 0..1.

    Used when the file has no ``Vatimetro``: the drone then follows how hard the
    machine vibrates rather than how much power it draws. This is explicitly a
    vibration envelope, never presented as power.
    """
    signals = [np.asarray(s, dtype=np.float64).reshape(-1) for s in signals if len(s)]
    if not signals:
        return np.zeros(0)
    n = min(len(s) for s in signals)

    acc = np.zeros(n)
    for s in signals:
        z = s[:n] - s[:n].mean()
        acc += z * z
    acc /= len(signals)

    env = np.sqrt(np.maximum(_moving_average(acc, max(1, int(window_s * fs_in))), 0.0))

    up, down = _poly_ratio(fs_in, fs_out, speed)
    env = resample_poly(env, up, down)
    return _normalise_control(env, fs_out, smooth_s)


# --------------------------------------------------------------------------
# drones
# --------------------------------------------------------------------------
def drone_numpy(ctrl: np.ndarray, fs: int, base_hz: float,
                span_semitones: float) -> np.ndarray:
    """Additive oscillator: pitch and brightness both follow the control curve.

    Returns mono (n,) in -1..1.
    """
    n = len(ctrl)
    if n == 0:
        return np.zeros(0)
    freq = base_hz * 2.0 ** (span_semitones / 12.0 * ctrl)
    phase = np.cumsum(2.0 * np.pi * freq / fs)

    out = np.zeros(n)
    for k, amp in enumerate((1.0, 0.6, 0.35, 0.2), start=1):
        # higher harmonics only appear when the machine works harder
        weight = amp * (0.2 + 0.8 * ctrl) ** (k - 1)
        out += weight * np.sin(k * phase + 0.37 * k)

    out *= 0.4 + 0.6 * ctrl                                # control also drives level
    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out /= peak
    return out


def drone_strauss(ctrl: np.ndarray, fs: int, duration_s: float,
                  base_hz: float, span_semitones: float) -> tuple[np.ndarray, list[str]]:
    """Same control curve, rendered by STRAUSS with its 'pitch_mapper' preset."""
    from strauss.generator import Synthesizer
    from strauss.score import Score
    from strauss.sonification import Sonification
    from strauss.sources import Objects

    notes: list[str] = []
    n = len(ctrl)

    # STRAUSS interpolates the control curve, 50 Hz is plenty
    step = max(1, int(fs / 50))
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    ctrl_ds = ctrl[idx]
    # STRAUSS interpolates over the fraction of the note (0..1), NOT seconds
    times = idx / max(1, n - 1)

    src = Objects(["pitch", "pitch_shift", "time_evo", "volume"])
    src.fromdict({
        "pitch": 0.0,                       # one note, chosen by the Score
        "pitch_shift": ctrl_ds,             # evolving: control -> pitch
        "time_evo": times,
        "volume": np.clip(0.45 + 0.55 * ctrl_ds, 0.0, 1.0),
    })
    src.apply_mapping_functions(
        map_lims={"pitch_shift": (0.0, 1.0)},
        param_lims={"pitch_shift": (0.0, span_semitones)},
    )
    score = Score([[STRAUSS_NOTE]], duration_s)
    synth = Synthesizer(params=None, samprate=fs)
    synth.load_preset(STRAUSS_PRESET)
    soni = Sonification(score, src, synth, "stereo", samprate=fs)
    soni.render()

    chans = [np.asarray(soni.out_channels[str(c)].values, dtype=np.float64)
             for c in (0, 1)]
    audio = np.column_stack([_fit_length(c, n) for c in chans])
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0:
        audio *= 0.9 / peak
    if abs(base_hz - 65.41) > 1.0:
        notes.append(f"STRAUSS drone is fixed at note {STRAUSS_NOTE}; "
                     f"drone_base_hz={base_hz:g} only applies to the numpy engine")
    return audio, notes


def make_drone(ctrl: np.ndarray, fs_out: int, n_out: int,
               settings: SonifySettings) -> DroneResult:
    """Build the drone from an already resampled 0..1 control curve."""
    ctrl = _fit_length(np.asarray(ctrl, dtype=np.float64), n_out)

    engine = settings.drone_engine
    if engine in ("auto", "strauss"):
        try:
            audio, notes = drone_strauss(
                ctrl, fs_out, n_out / fs_out,
                settings.drone_base_hz, settings.drone_span_semitones,
            )
            return DroneResult(audio, "strauss", notes)
        except Exception as exc:  # noqa: BLE001 - any STRAUSS failure must degrade
            if engine == "strauss":
                raise
            notes = [f"STRAUSS unavailable ({type(exc).__name__}: {exc}); "
                     f"used the numpy drone instead"]
            mono = drone_numpy(ctrl, fs_out, settings.drone_base_hz,
                               settings.drone_span_semitones)
            return DroneResult(np.column_stack([mono, mono]),
                               "numpy (STRAUSS fallback)", notes)

    mono = drone_numpy(ctrl, fs_out, settings.drone_base_hz,
                       settings.drone_span_semitones)
    return DroneResult(np.column_stack([mono, mono]), "numpy", [])


# --------------------------------------------------------------------------
# full render
# --------------------------------------------------------------------------
def _resolve_channel(rec: Recording, name: str, role: str) -> str:
    if name in rec.channels:
        return name
    raise ValueError(
        f"{role} channel '{name}' is not in this recording. "
        f"Available channels: {list(rec.channels)}"
    )

def _resolve_power_channel(rec: Recording) -> str | None:
    layout = getattr(rec, "layout", None)
    if layout == "timestamped":
        if "Current - Spindle L1" in rec.channels:
            return "Current - Spindle L1"
        return next((k for k in rec.channels if "Spindle L1" in k), None)
    if rec.power_channel and rec.power_channel in rec.channels:
        return rec.power_channel
    if "Vatimetro" in rec.channels:
        return "Vatimetro"
    return None

def sonify_recording(rec: Recording, settings: SonifySettings | None = None) -> SonifyResult:
    settings = settings or SonifySettings()
    notes: list[str] = list(rec.warnings)

    left_name = _resolve_channel(rec, settings.left or rec.default_left, "left")
    right_name = _resolve_channel(rec, settings.right or rec.default_right, "right")

    # ---- drone source ----------------------------------------------------
    mode = settings.drone_source
    power_ch = _resolve_power_channel(rec)

    if mode == "auto":
        mode = "power" if power_ch else "envelope"
    if mode == "power" and not power_ch:
        raise ValueError(
            "drone source 'power' requested, but no power/current channel was found "
            f"in rec.channels ({list(rec.channels.keys())}). "
            "Use drone_source='envelope' or 'off'."
        )

    vib = audify(rec.channels[left_name], rec.channels[right_name],
                 rec.fs, settings.out_sr, settings.speed)
    n_out = len(vib)

    if mode == "off":
        return _finish(vib, n_out, rec, settings, left_name, right_name,
                       np.zeros_like(vib), "off", "off", "drone off", notes)

    if mode == "power":
        ctrl = power_control(rec.channels[power_ch], rec.fs,
                             settings.out_sr, settings.speed)
        label = f"{power_ch} (spindle power / current)"
    else:
        ctrl = envelope_control([rec.channels[left_name], rec.channels[right_name]],
                                rec.fs, settings.out_sr, settings.speed,
                                settings.envelope_window_s)
        label = (f"RMS envelope of {left_name}/{right_name} "
                 f"({settings.envelope_window_s * 1000:.0f} ms window, no Vatimetro)")
        if rec.power_channel is None and settings.drone_source == "auto":
            notes.append(
                f"no {rec.power_channel or 'Vatimetro'} column: the drone follows the "
                f"accelerometer RMS envelope, not spindle power"
            )

    drone = make_drone(ctrl, settings.out_sr, n_out, settings)
    notes.extend(drone.notes)

    return _finish(vib, n_out, rec, settings, left_name, right_name,
                   drone.audio[:n_out], mode, drone.engine, label, notes)


def _finish(vib: np.ndarray, n_out: int, rec: Recording, settings: SonifySettings,
            left_name: str, right_name: str, drone_audio: np.ndarray,
            mode: str, engine: str, label: str, notes: list[str]) -> SonifyResult:
    mix = (settings.gain_vibration * vib
           + settings.gain_drone * drone_audio[:n_out])

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0:
        mix *= settings.peak / peak

    return SonifyResult(
        audio=mix.astype(np.float32),
        sr=int(settings.out_sr),
        speed=settings.speed,
        duration_s=n_out / settings.out_sr,
        source_duration_s=rec.duration_s,
        drone_engine=engine,
        drone_source=mode,
        drone_label=label,
        left=left_name,
        right=right_name,
        notes=notes,
    )


def wav_bytes(result: SonifyResult) -> bytes:
    """WAV as bytes (for st.audio)."""
    buf = io.BytesIO()
    sf.write(buf, result.audio, result.sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def write_wav(path: str | Path, result: SonifyResult) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), result.audio, result.sr, subtype="PCM_16")
    return path

