"""Shared filesystem safety guards for `skill-audit` output entry points."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable


def _canon_path_obj(p: Path) -> Path:
    return Path(os.path.normcase(str(p.resolve())))


def validate_out_path(
    out_arg: str | Path,
    protected_paths: Iterable[Path],
) -> tuple[Path | None, str]:
    """Validate that `out_arg` does not collide with any protected input path or directory.

    Protects:
      - Existing directories passed directly as `--out`.
      - Exact canonical path matches (including relative aliases and symlinks).
      - Existing files inside any protected input directory (including excluded dirs
        such as `backup/SKILL.md` and log directory files).
      - Hardlinks / OS aliases via `os.path.samefile`, failing closed on `OSError`.
    """
    out_p = Path(out_arg)
    try:
        out_resolved = _canon_path_obj(out_p)
    except OSError as exc:
        return None, f"Cannot resolve --out path ({out_p}): {exc}"

    try:
        out_exists = out_p.exists()
        if out_exists and out_p.is_dir():
            return None, f"--out path ({out_p}) is an existing directory. Refusing to write."
    except OSError as exc:
        return None, f"Cannot inspect --out path ({out_p}): {exc}. Refusing to write."

    for pp in protected_paths:
        try:
            if not pp.exists():
                continue
            pp_resolved = _canon_path_obj(pp)
            pp_is_dir = pp.is_dir()
        except OSError as exc:
            return None, f"Cannot verify input path ({pp}): {exc}. Refusing to overwrite."

        if pp_resolved == out_resolved:
            return None, f"--out path ({out_p}) collides with input path ({pp}). Refusing to overwrite."

        if pp_is_dir and out_exists:
            try:
                if out_resolved.is_relative_to(pp_resolved):
                    return (
                        None,
                        f"--out path ({out_p}) points to an existing file inside protected input directory ({pp}). Refusing to overwrite.",
                    )
            except (OSError, ValueError) as exc:
                return (
                    None,
                    f"Cannot verify containment between --out ({out_p}) and input directory ({pp}): {exc}. Refusing to overwrite.",
                )

        if out_exists:
            try:
                if os.path.samefile(out_p, pp):
                    return (
                        None,
                        f"--out path ({out_p}) refers to the same file as input path ({pp}). Refusing to overwrite.",
                    )
            except OSError as exc:
                return (
                    None,
                    f"Cannot verify file identity between --out ({out_p}) and input ({pp}): {exc}. Refusing to overwrite.",
                )

    return out_p, ""
