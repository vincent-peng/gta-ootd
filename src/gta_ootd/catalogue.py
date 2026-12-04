"""Read item names and slot eligibility from verified catalogue bytes."""
from contextlib import closing
from dataclasses import dataclass
import sqlite3

from .slots import LABELS


@dataclass
class Catalogue:
    items: dict[str, str]
    pools: dict[str, set[str]]


def read_items(data: bytes) -> Catalogue:
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(data)
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("PRAGMA query_only = ON")
        rows = db.execute("SELECT internal_id, name FROM items").fetchall()
        items = dict(rows)
        if len(items) != len(rows):
            raise ValueError("Wardrobe item IDs must be distinct.")
        pools = {slot: set() for slot in LABELS}
        for kit, slot in db.execute("SELECT internal_id, slot FROM item_slots"):
            if kit not in items or slot not in pools:
                raise ValueError(f"Invalid wardrobe slot assignment for {kit!r}: {slot!r}.")
            pools[slot].add(kit)
    return Catalogue(items, pools)
