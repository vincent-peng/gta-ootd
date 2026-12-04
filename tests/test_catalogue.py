"""An operator controls which garments can match each item."""
from contextlib import closing
from sqlite3 import connect
import unittest

from gta_ootd.catalogue import read_items
from gta_ootd.gallery import MatchReview


def catalogue(assignments):
    with closing(connect(":memory:")) as db:
        db.execute("CREATE TABLE items(internal_id TEXT, name TEXT)")
        db.execute("CREATE TABLE item_slots(internal_id TEXT, slot TEXT)")
        db.execute("INSERT INTO items VALUES('cafe4101', 'Studio Jacket')")
        db.executemany("INSERT INTO item_slots VALUES(?, ?)", assignments)
        return read_items(db.serialize())


class CatalogueTests(unittest.TestCase):
    def test_only_assigned_slots_match_regardless_of_display_name(self):
        result = catalogue([("cafe4101", "coat"), ("cafe4101", "vest")])
        self.assertEqual({slot for slot, ids in result.pools.items() if "cafe4101" in ids},
                         {"coat", "vest"})

    def test_invalid_item_and_invalid_slot_are_reported(self):
        for assignment in [("cafe4102", "jacket"), ("cafe4101", "unknown")]:
            with self.subTest(assignment=assignment), self.assertRaisesRegex(ValueError, "slot assignment"):
                catalogue([assignment])

    def test_reviewed_item_needs_a_slot(self):
        review = MatchReview.model_validate({
            "scope": "public-matching", "catalogue_sha256": "1" * 64, "evidence_sha256": "2" * 64,
            "reviewed_by": "Studio", "reviewed_on": "2026-12-04",
            "references": [{"kit": "cafe4101", "file": "jacket.png", "sha256": "3" * 64, "source": "Studio"}],
        })
        with self.assertRaisesRegex(ValueError, "at least one garment slot"):
            review.reviewed_kits(catalogue([]))
