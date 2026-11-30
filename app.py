"""Streamlit front end: listen to one recording, or compare two side by side.

    streamlit run app.py

Everything is chosen per panel: which file, which recording inside that file
(the real files hold many), which channel goes left and which right, and where
the drone takes its control signal from.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import spectrogram

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.core import SonifySettings, sonify_recording, wav_bytes
from cnc_sonify.loader import (ParquetReadError, ParquetSource, SchemaError,
                               list_parquet_files)
from cnc_sonify.paths import project_path

HERE = project_path()

st.set_page_config(page_title="CNC tool sonification", layout="wide")


@st.cache_resource(show_spinner="Reading parquet…")
def get_source(path: str) -> ParquetSource:
    return ParquetSource(path)


@st.cache_data(show_spinner="Sonifying…")
def render_wav(path: str, index: int, left: str, right: str, sr: int,
               speed: float, gv: float, gd: float, drone_source: str,
               engine: str):
    rec = get_source(path).load(index)
    return sonify_recording(
        rec, SonifySettings(out_sr=sr, speed=speed, gain_vibration=gv,
                            gain_drone=gd, drone_source=drone_source,
                            drone_engine=engine, left=left, right=right)
    )


def plot_audio(audio: np.ndarray, sr: int, left_name: str, right_name: str, y_max: int=12000):
    """Waveform envelope (both channels) + spectrogram of the mix."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.2),
                                   gridspec_kw={"height_ratios": [1, 1.6]})
    t = np.arange(len(audio)) / sr

    step = max(1, len(audio) // 3000)
    env = audio[::step]
    te = t[::step]
    ax1.plot(te, env[:, 0], lw=0.5, color="#2a6ebb", label=f"{left_name} (L)")
    ax1.plot(te, env[:, 1], lw=0.5, color="#d1743b", alpha=0.8,
             label=f"{right_name} (R)")
    ax1.set_xlim(0, t[-1] if len(t) else 1)
    ax1.set_ylabel("amplitude")
    ax1.legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    ax1.tick_params(labelsize=6)

    mono = audio.mean(axis=1)
    f, tt, sxx = spectrogram(mono, fs=sr, nperseg=2048, noverlap=1536)
    ax2.pcolormesh(tt, f, 10 * np.log10(sxx + 1e-12), shading="auto",
                   cmap="magma", vmin=-110, vmax=-30)
    ax2.set_ylabel("frequency (Hz)")
    ax2.set_xlabel("time (s)")
    ax2.set_ylim(0, min(y_max, sr / 2))
    ax2.tick_params(labelsize=6)

    fig.tight_layout()
    return fig


def status_badge(rec) -> str:
    if rec.defective is None:
        extra = f" (break={rec.defective_raw!r})" if rec.defective_raw is not None else ""
        return f"🟡 tool status unknown{extra}"
    return "🔴 **DEFECTIVE tool**" if rec.defective else "🟢 **healthy tool**"


def show_read_error(name: str, exc: ParquetReadError) -> None:
    """Unreadable file: exception type, message and every column found, as code.

    Code formatting matters: a bare ``__index_level_0__`` in Streamlit markdown
    is rendered as bold, which is how the underscores disappear from a copied
    error message.
    """
    cols = ", ".join(f"`{c}`" for c in exc.columns) if exc.columns \
        else "none could be listed (the file could not be opened)"
    st.error(
        f"`{name}` could not be read\n\n"
        f"**exception:** `{exc.exception_type}`: `{exc.exception_message}`\n\n"
        f"**columns found in the file ({len(exc.columns)}):** {cols}"
    )
    with st.expander("Full traceback and file details"):
        st.caption(f"file: `{exc.path}` · exception type: `{exc.exception_type}`")
        st.markdown("**columns found in the file:**")
        st.code("\n".join(exc.columns) if exc.columns
                else "(no columns could be listed)", language="text")
        st.markdown("**traceback:**")
        st.code(exc.traceback_text, language="text")


def render_panel(slot: str, col, files: list[str], names: list[str],
                 default_file: int, settings: dict) -> None:
    with col:
        name = st.selectbox(f"File {slot}", names, index=default_file,
                            key=f"{slot}_file")
        path = files[names.index(name)]
        try:
            src = get_source(path)
        except SchemaError as exc:
            st.error(str(exc))
            return
        except ParquetReadError as exc:
            show_read_error(name, exc)
            return
        except Exception as exc:  # noqa: BLE001 - unreadable file, show why
            st.error(f"`{name}`: could not be read "
                     f"(`{type(exc).__name__}`: `{exc}`)")
            return

        infos = src.infos()
        idx = st.selectbox(
            "Recording", list(range(len(infos))),
            format_func=lambda i: infos[i].label(),
            key=f"{slot}_row_{name}",
        )
        rec = src.load(idx)

        accel = src.accel_channels
        cols = st.columns(2)
        with cols[0]:
            left = st.selectbox(
                "Left ear", accel,
                index=accel.index(rec.default_left) if rec.default_left in accel else 0,
                key=f"{slot}_left_{name}",
            )
        with cols[1]:
            right = st.selectbox(
                "Right ear", accel,
                index=accel.index(rec.default_right) if rec.default_right in accel else min(1, len(accel) - 1),
                key=f"{slot}_right_{name}",
            )

        drone_opts = ["auto", "power", "envelope", "off"] if src.power_channel \
            else ["auto", "envelope", "off"]
        drone_source = st.selectbox(
            "Drone source", drone_opts, index=0, key=f"{slot}_drone_{name}",
            help="auto: Vatimetro when the file has one, otherwise the "
                 "accelerometer RMS envelope. 'off' disables the drone.",
        )

        st.subheader(name)
        st.markdown(status_badge(rec))
        st.caption(
            f"recording {idx + 1} of {len(infos)} (row index {idx}) · "
            f"{rec.n_samples:,} samples · {rec.fs:g} Hz · "
            f"{rec.duration_s:.1f} s · layout `{rec.layout}`"
        )
        if rec.variables:
            table = pd.DataFrame(
                [(k, str(v)) for k, v in rec.variables.items()],
                columns=["cutting variable", "value"],
            )
            st.dataframe(table, hide_index=True,
                         height=min(38 + 26 * len(table), 250))

        try:
            res = render_wav(path, idx, left, right, settings["out_sr"],
                             settings["speed"], settings["gain_vibration"],
                             settings["gain_drone"], drone_source,
                             settings["drone_engine"])
        except Exception as exc:  # noqa: BLE001 - surface any render error in the UI
            st.exception(exc)
            return

        st.audio(wav_bytes(res), format="audio/wav")
        st.caption(
            f"{res.duration_s:.2f} s at {res.sr / 1000:.1f} kHz "
            f"({settings['speed']:g}× speed) · L={res.left} · R={res.right}"
        )
        st.caption(f"drone: {res.drone_label} · engine {res.drone_engine}")
        for note in res.notes:
            st.caption(f"⚠️ {note}")

        fig = plot_audio(res.audio, res.sr, res.left, res.right)
        st.pyplot(fig, width="stretch")
        plt.close(fig)


# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    data_dir = st.text_input("Parquet folder", str(HERE / "data" / "ideko" / "unprocessed"))

    speed = st.select_slider(
        "Playback speed-up", options=[1, 2, 4, 8],
        value=int(AUDIO_DEFAULTS["speed"]),
        help="4096 Hz native playback is dull and many players reject it; "
             "the file is written at the output rate and sped up by this factor.",
    )
    out_sr = st.selectbox("Output sample rate (Hz)", [48000, 44100], index=0)

    st.markdown("**Layer levels**")
    gv = st.slider("Vibration (audification)", 0.0, 1.0,
                   AUDIO_DEFAULTS["gain_vibration"], 0.05)
    gd = st.slider("Drone", 0.0, 1.0, AUDIO_DEFAULTS["gain_drone"], 0.05)

    engine = st.selectbox(
        "Drone engine", ["auto", "numpy", "strauss"], index=0,
        help="'auto' uses STRAUSS when installed, numpy otherwise.",
    )

settings = {
    "out_sr": out_sr,
    "speed": float(speed),
    "gain_vibration": gv,
    "gain_drone": gd,
    "drone_engine": engine,
}

# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
st.title("CNC steel milling — tool-condition sonification")
st.caption(
    "Two accelerometer channels are audified (left/right ear); a drone follows "
    "Vatimetro spindle power, or the accelerometer RMS envelope when the file "
    "has no Vatimetro."
)

files = [str(p) for p in list_parquet_files(data_dir)]
if not files:
    st.warning(
        f"No .parquet files in `{data_dir}`. "
        "Run `python make_demo_data.py` to create the synthetic demo set."
    )
    st.stop()

names = [Path(f).name for f in files]
col_a, col_b = st.columns(2)
render_panel("A", col_a, files, names, 0, settings)
render_panel("B", col_b, files, names, min(1, len(names) - 1), settings)
