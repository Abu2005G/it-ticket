from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

LABELS = ("category", "subcategory", "priority", "intent")


@lru_cache(maxsize=1)
def taxonomy() -> dict:
    with open(Path(__file__).with_name("taxonomy.yaml")) as f:
        return yaml.safe_load(f)


def categories() -> list[str]:
    return list(taxonomy()["categories"])


def subcategories(category: str | None = None) -> list[str]:
    cats = taxonomy()["categories"]
    if category:
        return list(cats.get(category, []))
    return [s for subs in cats.values() for s in subs]


def priorities() -> list[str]:
    return list(taxonomy()["priorities"])


def intents() -> list[str]:
    return list(taxonomy()["intents"])
