import argparse
from pathlib import Path

from cnc_sonify.config import AUDIO_DEFAULTS
from cnc_sonify.core import DRONE_SOURCES


def add_audio_arguments(ap: argparse.ArgumentParser) -> None:
    """Add options shared by all sonification scripts."""

    ap.add_argument("--left", default=None,
                    help="channel for the left ear")
    ap.add_argument("--right", default=None,
                    help="channel for the right ear")

    ap.add_argument("--sr", type=int, default=AUDIO_DEFAULTS["out_sr"],
                    help="output sample rate (44100 or 48000)")
    ap.add_argument("--vibration", type=float,
                    default=AUDIO_DEFAULTS["gain_vibration"])
    ap.add_argument("--drone", type=float,
                    default=AUDIO_DEFAULTS["gain_drone"],
                    help="drone level (0 turns the layer silent)")

    ap.add_argument("--drone-source", default=AUDIO_DEFAULTS["drone_source"],
                    choices=list(DRONE_SOURCES))
    ap.add_argument("--drone-engine", default=AUDIO_DEFAULTS["drone_engine"],
                    choices=["auto", "numpy", "strauss"])

    ap.add_argument("--debug", action="store_true",
                    help="print full tracebacks when an error occurs")