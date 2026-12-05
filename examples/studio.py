# SPDX-License-Identifier: MIT
"""Make three fictional reference jackets, a separate crop, and a blank scan control."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from PIL import Image, ImageDraw


JACKETS = [
    ("cafe4101", "Teal Studio Jacket", "#168d88"),
    ("cafe4102", "Coral Studio Jacket", "#d56356"),
    ("cafe4103", "Ochre Studio Jacket", "#bd922d"),
]


def jacket(colour):
    image = Image.new("RGBA", (112, 128))
    draw = ImageDraw.Draw(image)
    draw.polygon([(36, 16), (48, 12), (56, 21), (64, 12), (76, 16), (98, 61),
                  (86, 70), (76, 46), (80, 106), (32, 106), (36, 46), (26, 70),
                  (14, 61)], fill=colour, outline="#283235", width=2)
    draw.line([(48, 12), (56, 29), (64, 12)], fill="#c9c8bf", width=2)
    draw.line([(56, 29), (56, 105)], fill="#273137", width=2)
    return image


def store_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def make(root):
    if root.exists():
        raise SystemExit("Choose a new demo directory.")
    bundle, refs = root / "wardrobe", root / "references"
    bundle.mkdir(parents=True)
    refs.mkdir()
    catalogue = bundle / "catalogue.sqlite"
    with sqlite3.connect(catalogue) as db:
        db.executescript("""
            CREATE TABLE items(internal_id TEXT PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE item_slots(
                internal_id TEXT NOT NULL REFERENCES items(internal_id),
                slot TEXT NOT NULL,
                PRIMARY KEY(internal_id, slot)
            );
        """)
        for kit, name, _ in JACKETS:
            db.execute("INSERT INTO items VALUES(?,?)", (kit, name))
            db.execute("INSERT INTO item_slots VALUES(?,?)", (kit, "jacket"))
    catalogue_digest = sha256(catalogue.read_bytes()).hexdigest()
    statement = (
        "The fictional Teal, Coral and Ochre Studio Jackets were drawn for the "
        "gta-ootd example in examples/studio.py. Vincent Peng dedicates the "
        "original designs, their three reference PNGs, jacket-crop.png, "
        "empty.png and the items and item_slots rows for cafe4101, cafe4102 and "
        "cafe4103 to the public under CC0 1.0 Universal.\n"
        "These materials may be displayed, adapted and used to build and share "
        "matching galleries, including commercially. Attribution is optional.\n"
        "https://creativecommons.org/publicdomain/zero/1.0/\n"
    ).encode("utf-8")
    evidence_digest = sha256(statement).hexdigest()
    (bundle / "public-display-evidence.txt").write_bytes(statement)
    (refs / "evidence.txt").write_bytes(statement)
    review = dict(catalogue_sha256=catalogue_digest, evidence_sha256=evidence_digest,
                  reviewed_by="Vincent Peng", reviewed_on="2026-12-05")
    store_json(bundle / "release.json", {"schema": 1, "outputs": {"catalogue.sqlite": catalogue_digest},
               "public_display": dict(review, scope="public-display", sources=["Studio example"])})
    references = []
    for kit, _, colour in JACKETS:
        path = refs / f"{kit}.png"
        jacket(colour).save(path)
        references.append(dict(kit=kit, file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                               source="Studio example"))
    store_json(refs / "review.json", dict(review, scope="public-matching", references=references))
    patch = jacket("#208b86").rotate(4, Image.Resampling.BICUBIC, expand=True)
    query = Image.new("RGB", (125, 145), "#c7c4bd")
    query.paste(patch, (3, 2), patch)
    query.save(root / "jacket-crop.png")
    Image.new("RGB", (240, 360), "#8c8c8c").save(root / "empty.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
