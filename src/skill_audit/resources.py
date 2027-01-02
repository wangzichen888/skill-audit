"""Read-only checks for local resource references and same-name skill packages."""

from __future__ import annotations

import hashlib
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RESOURCE_DIRS = ("scripts", "references", "assets", "agents")
_MAX_ENTRIES = 10_000
_MAX_BYTES = 256 * 1024 * 1024


def _link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def check_reference(root: Path, relative: str) -> str:
    """Check only local descendants, without following symlinks or junctions."""
    parts = relative.replace("\\", "/").split("/")
    if any(p == ".." or ":" in p or "\0" in p for p in parts):
        return "unchecked"
    current = root
    for part in parts:
        if part in ("", "."):
            continue
        if os.name == "nt":
            reserved = os.path.isreserved(part) if hasattr(os.path, "isreserved") else Path(part).is_reserved()
            if reserved or part.endswith((" ", ".")):
                return "unchecked"
        current /= part
        try:
            info = current.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return "missing"
        except (OSError, ValueError):
            return "unchecked"
        if _link(info):
            return "unchecked"
    return "present"


@dataclass
class _Inventory:
    hashes: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    entry_id: tuple[int, int] | None = None

    def state(self, name: str) -> str:
        if name in self.hashes:
            return self.hashes[name]
        if any(p.as_posix() in self.skipped for p in (Path(name), *Path(name).parents)):
            return "unchecked"
        return "missing"


def _inventory(entry: Path) -> _Inventory:
    result = _Inventory()
    pending = [entry.parent / d for d in reversed(RESOURCE_DIRS)] + [entry]
    remaining = _MAX_BYTES
    visited = 0
    while pending:
        path = pending.pop()
        name = path.relative_to(entry.parent).as_posix()
        visited += 1
        if visited > _MAX_ENTRIES:
            result.skipped["."] = "entry_limit"
            break
        try:
            info = path.lstat()
            if _link(info):
                result.skipped[name] = "link"
            elif stat.S_ISDIR(info.st_mode):
                # Limit the work queue even for a single extremely wide directory.
                children = []
                with os.scandir(path) as items:
                    for child in items:
                        if child.name in (".git", "__pycache__"):
                            continue
                        if visited + len(pending) + len(children) >= _MAX_ENTRIES:
                            result.skipped[name] = "entry_limit"
                            break
                        children.append(path / child.name)
                    else:
                        pending.extend(sorted(children, key=lambda p: p.name, reverse=True))
            elif not stat.S_ISREG(info.st_mode):
                result.skipped[name] = "special_file"
            elif info.st_size > remaining:
                result.skipped[name] = "byte_limit"
            else:
                if path == entry and info.st_ino:
                    result.entry_id = (info.st_dev, info.st_ino)
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    while block := stream.read(128 * 1024):
                        remaining -= len(block)
                        if remaining < 0:
                            result.skipped[name] = "byte_limit"
                            break
                        digest.update(block)
                    else:
                        result.hashes[name] = digest.hexdigest()
        except FileNotFoundError:
            if name not in RESOURCE_DIRS:
                result.skipped[name] = "unreadable"
        except OSError:
            result.skipped[name] = "unreadable"
    return result


def compare_packages(entries: list[Path]) -> dict[str, Any]:
    """Copy numbers are 1-based indices into the existing duplicate group's paths."""
    inventories = [_inventory(entry) for entry in entries]
    skipped = [
        {"copy": i, "path": path, "reason": reason}
        for i, inv in enumerate(inventories, 1)
        for path, reason in sorted(inv.skipped.items())
    ]
    names = sorted(set().union(*(inv.hashes for inv in inventories)))
    differences = []
    for name in names:
        states = [inv.state(name) for inv in inventories]
        if len(set(states) - {"unchecked"}) > 1:
            differences.append({"path": name, "copies": states})
    ids: dict[tuple[int, int], list[int]] = {}
    for i, inv in enumerate(inventories, 1):
        if inv.entry_id:
            ids.setdefault(inv.entry_id, []).append(i)
    return {
        "status": "different" if differences else "incomplete" if skipped else "identical",
        "differences": differences,
        "skipped": skipped,
        "shared_entry_files": [copies for copies in ids.values() if len(copies) > 1],
    }


def package_details(package: dict[str, Any]) -> list[str]:
    """Human-readable lines shared by Markdown and HTML."""
    lines = []
    for diff in package.get("differences", []):
        states = ", ".join(f"#{i} {value[:12]}" for i, value in enumerate(diff["copies"], 1))
        present = set(diff["copies"]) - {"missing", "unchecked"}
        change = "different bytes" if len(present) > 1 else "missing in some copies"
        lines.append(f"{diff['path']} ({change}) — {states}")
    for item in package.get("skipped", []):
        lines.append(f"#{item['copy']} {item['path']} unchecked ({item['reason']})")
    for copies in package.get("shared_entry_files", []):
        lines.append("Same physical SKILL.md file for " + ", ".join(f"#{i}" for i in copies))
    return lines
