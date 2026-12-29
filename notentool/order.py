"""Reihenfolge mehrerer hochgeladener Dateien."""

from __future__ import annotations

import re


def natural_key(name: str) -> list:
    """Sortiert 'Seite 2' vor 'Seite 10'."""
    return [(0, int(p), "") if p.isdigit() else (1, 0, p.lower())
            for p in re.split(r"([0-9]+)", name) if p]


def update_order(order: list[str], names: dict[str, str]) -> list[str]:
    """Behält die gewählte Reihenfolge; neue Dateien kommen nach Namen sortiert dahinter."""
    kept = [i for i in order if i in names]
    new = [i for i in names if i not in kept]
    return kept + sorted(new, key=lambda i: natural_key(names[i]))


def move(order: list[str], item: str, direction: int) -> list[str]:
    """Tauscht eine Datei mit ihrer Nachbarin."""
    result = list(order)
    old = result.index(item)
    new = old + direction
    if 0 <= new < len(result):
        result[old], result[new] = result[new], result[old]
    return result
