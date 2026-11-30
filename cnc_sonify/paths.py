"""Path helpers so demo data and default outputs do not depend on the cwd.

Everything resolves against the folder that contains ``app.py`` /
``sonify.py``, which is what makes the project work when it is launched from
VS Code, another directory, or a bare ``python /path/to/sonify.py``.
"""

from __future__ import annotations

from pathlib import Path

# cnc_sonify/paths.py -> cnc_sonification/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def project_path(*parts: str) -> Path:
    """A path inside the project folder, whatever the current directory is."""
    return PROJECT_ROOT.joinpath(*parts)


def resolve_input(path: str | Path) -> Path:
    """Resolve a user-given input path.

    Absolute paths are returned untouched. A relative path is taken relative
    to the current directory when it exists there (normal CLI behaviour) and
    otherwise relative to the project folder, so ``data/demo/x.parquet`` works
    from any working directory.
    """
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    candidate = PROJECT_ROOT / p
    return candidate if candidate.exists() else p.resolve()


def resolve_output(path: str | Path) -> Path:
    """Relative output paths land in the project folder, not the cwd."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)

