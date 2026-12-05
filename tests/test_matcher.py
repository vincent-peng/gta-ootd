"""Regression checks for public crop, geometry and pool boundaries."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from gta_ootd import cli
from gta_ootd.matcher import (Detection, LABELS, digest, garment_boxes, jacket_front, load_gallery,
                              load_gallery_views, match_people, moda_pixels, rank_crop)


class PublicMatcherTests(unittest.TestCase):
    def test_public_preprocess_preserves_moda_pixel_recipe(self):
        # Exercise asymmetric padding and transparency with generated pixels.
        for size, expected in (
            ((4, 7), "8c242fc38f15beaf2ea5132cb03c1e0bc5025448c4127651df6a9aa537d31df9"),
            ((11, 5), "bedb54ebde92091f2803593eec6545e190f7cedcc17d84539130d792c5b20f76"),
        ):
            image = Image.frombytes("RGBA", size, bytes(i*37 % 256 for i in range(size[0]*size[1]*4)))
            self.assertEqual(sha256(moda_pixels(image).tobytes()).hexdigest(), expected)

    def test_each_wearer_searches_the_correct_pixels_and_only_the_published_pool(self):
        class Detections:
            def detect(self, image, terms, threshold):
                if list(terms) == ["person"]:
                    return [Detection("person", "person", score, box) for score, box in (
                        (.88, (50, 0, 100, 80)), (.94, (0, 0, 50, 80)),
                        (.9, (1, 1, 49, 79)), (.8, (99, 0, 100, 4)))]
                if "tank top" in terms:
                    return [Detection("shirt", "shirt", .9, (4, 15, 45, 68)),
                            Detection("shoes", "shoes", .8, (2, 70, 20, 80))]
                return []

        image = Image.new("RGB", (100, 80), "red")
        image.paste("blue", (50, 0, 100, 80))
        def encode(crops):
            return np.asarray([[1, 0] if crop.getpixel((0, 0)) == (255, 0, 0) else [0, 1] for crop in crops])
        kits = np.array(["lucia-red", "jason-blue", "ineligible-red"])
        gallery = (kits, np.array([[1, 0], [0, 1], [1, 0]]),
                   {"shirt": np.array([0, 1]), "shoes": np.array([], dtype=int)})
        left, right = match_people(image, Detections(), gallery, encode)
        for person, expected, left_edge in [(left, kits[:2].tolist(), .04), (right, kits[1::-1].tolist(), .54)]:
            self.assertEqual(person["character"], "")
            region, = person["regions"]
            self.assertEqual(region["kits"], expected)
            self.assertAlmostEqual(region["box"][0], left_edge)
            rank = person["rankings"][region["id"]]
            self.assertEqual(rank["ordered_kits"], expected)
            self.assertEqual(rank["search_wardrobe"], "both")
            self.assertEqual(rank["top_scores"], [1, 0])

    def test_open_jacket_can_surround_an_existing_shirt(self):
        subject = Image.new("RGB", (60, 100))
        shirt = Detection("shirt", "tank top", .51, (22, 25, 38, 50))
        jacket = Detection("jacket", "open jacket", .49, (7, 19, 52, 62))
        neighbour = Detection("jacket", "open jacket", .70, (0, 10, 14, 63))

        def detect(view, terms, threshold):
            if terms.get("jeans") == "pants":
                return [shirt]
            if "open jacket" in terms:
                self.assertIs(view, subject)
                self.assertEqual(threshold, .45)
                self.assertIsNone(terms["unbuttoned shirt"])
                return [neighbour, jacket]
            self.assertNotEqual(terms.get("t-shirt"), "shirt")
            return []

        self.assertEqual(garment_boxes(subject, Mock(detect=detect), {"shirt", "jacket"}), [shirt, jacket])

    def test_torso_search_uses_wearer_coordinates_and_respects_other_clothing(self):
        subject = Image.frombytes("L", (40, 100), bytes(range(200)) * 20)
        box = (5, 19, 37, 58)
        shirt = Detection("shirt", "t-shirt", .50, box)
        coat = Detection("coat", "coat", .55, box)
        for primary in ([], [coat]):
            with self.subTest(primary=primary):
                def detect(view, terms, threshold):
                    self.assertNotIn("open jacket", terms)  # No published jacket pool.
                    if terms.get("coat") == "coat":
                        return primary
                    if terms.get("t-shirt") == "shirt":
                        self.assertEqual(threshold, .40)
                        self.assertIsNone(terms["bare chest"])
                        if view is not subject:
                            self.assertEqual(view.size, (40, 70))
                            self.assertEqual(view.tobytes(), subject.crop((0, 0, 40, 70)).tobytes())
                        return [shirt]
                    return []

                self.assertEqual(garment_boxes(subject, Mock(detect=detect), {"shirt", "coat"}), primary or [shirt])

    def test_weak_shirt_needs_agreement_in_the_shared_field_of_view(self):
        subject = Image.new("RGB", (48, 100))
        upper = Detection("shirt", "tank top", .41, (3, 19, 43, 70))
        full = Detection("shirt", "t-shirt", .43, (3, 19, 43, 99))
        disjoint = Detection("shirt", "t-shirt", .44, (20, 0, 29, 10))
        for proposals, expected in [([], []), ([disjoint], []),
                                    ([full], [Detection("shirt", "t-shirt", .43, full.box, .41)])]:
            with self.subTest(proposals=proposals):
                def detect(view, terms, threshold):
                    if terms.get("t-shirt") != "shirt":
                        return []
                    return proposals if view is subject else [upper]
                self.assertEqual(garment_boxes(subject, Mock(detect=detect), {"shirt"}), expected)

    def test_overlapping_shirt_and_one_piece_compete_on_wardrobe_evidence(self):
        subject = Image.new("RGB", (40, 100), "teal")
        box = (1, 21, 39, 99)

        def detect(view, terms, threshold):
            if terms.get("person") == "person":
                return [Detection("person", "person", .94, (0, 0, 40, 100))]
            if terms.get("jumpsuit") == "one-piece":
                return [Detection("one-piece", "jumpsuit", .55, box)]
            if terms.get("t-shirt") == "shirt":
                return [Detection("shirt", "t-shirt", .42, (1, 21, 39, min(99, view.height)))]
            return []

        pools = {"shirt": np.array([0]), "one-piece": np.array([1])}
        for vectors, winner in [([[1, 0], [0, 1]], "shirt"), ([[0, 1], [1, 0]], "one-piece"),
                                ([[1, 0], [1, 0]], "one-piece")]:
            with self.subTest(vectors=vectors):
                gallery = (np.array(["top", "suit"]), np.array(vectors), pools)
                wearer, = match_people(subject, Mock(detect=detect), gallery, lambda crops: np.tile([1, 0], (len(crops), 1)))
                self.assertEqual([r["slot"] for r in wearer["regions"]], [winner])
                self.assertEqual(list(wearer["rankings"]), [winner + "-0"])

    def test_jacket_front_refines_only_whole_crop_shortlist(self):
        crop = Image.new("RGB", (60, 60), "coral")
        reference = Image.new("RGBA", (100, 80))
        reference.paste(crop, (20, 10))
        self.assertEqual(jacket_front(reference, reference=True).size, (20, 60))
        self.assertEqual(jacket_front(Image.new("RGB", (2, 3)), reference=True).height, 3)
        whole = np.linspace(.96, .31, 66)
        detail = np.zeros(66)
        detail[[5, 12, 65]] = [.92, .919, .99]
        def vectors(cosines):
            return np.column_stack((cosines, np.sqrt(1 - cosines**2))).astype(np.float32)
        def encode(crops):
            self.assertEqual([c.size for c in crops], [(40, 60)])
            return np.array([[1, 0]])
        query = np.array([1, 0])
        order, scores = rank_crop(crop, query, vectors(whole), vectors(detail), encode)
        self.assertEqual(order[:3].tolist(), [0, 5, 12])
        self.assertEqual(order[-1], 65)
        self.assertTrue(np.all(np.diff(scores[order]) <= 0))
        original, _ = rank_crop(crop, query, vectors(whole), None, encode)
        self.assertEqual(original.tolist(), list(range(66)))

    def test_front_vector_rows_follow_only_eligible_jackets(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "gallery.npz"
            vectors = np.eye(2, 768, dtype=np.float32)
            allowed = np.zeros((2, len(LABELS)), dtype=bool)
            allowed[0, list(LABELS).index("shirt")] = True
            allowed[1, list(LABELS).index("jacket")] = True
            arrays = dict(kits=["shirt", "jacket"], vectors=vectors, allowed=allowed, slot_names=list(LABELS))
            np.savez(path, **arrays)
            self.assertIsNone(load_gallery_views(path, digest(path))[1])
            np.savez(path, **arrays, jacket_fronts=vectors[1:])
            (_, _, pools), fronts = load_gallery_views(path, digest(path))
            self.assertEqual(pools["jacket"].tolist(), [1])
            np.testing.assert_array_equal(fronts, vectors[1:])
            for invalid in (vectors, np.zeros_like(vectors[1:]), vectors[1:].astype(np.float64)):
                np.savez(path, **arrays, jacket_fronts=invalid)
                with self.assertRaises(ValueError):
                    load_gallery_views(path, digest(path))

    def test_changed_gallery_and_invalid_pool_fail_before_inference(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "gallery.npz"
            vectors = np.zeros((1, 768), dtype=np.float32)
            vectors[0, 0] = 1
            np.savez(path, kits=["a"], vectors=vectors, allowed=np.ones((1, len(LABELS)), dtype=float),
                     slot_names=list(LABELS))
            with self.assertRaises(ValueError):
                load_gallery(path, "0" * 64)
            with self.assertRaises(ValueError):
                load_gallery(path, digest(path))


class ScanCommandTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "result"
        self.report = self.output / "public-match.json"
        self.release_id = "a" * 64
        names = {"cafe4101": "Teal", "cafe4102": "Coral", "cafe4103": "Ochre", "cafe4104": "Fern"}
        snapshot = ("b" * 64, Mock(items=names))
        self.enterContext(patch.object(cli.gallery, "public_catalogue", return_value=snapshot))
        self.enterContext(patch.object(cli.gallery, "public_pip_release", return_value=Mock(release_id=self.release_id)))

    def scan(self, run, *options):
        argv = ["gta-ootd", "scan", "wardrobe", "picture.png", str(self.output), *options]
        with patch("sys.argv", argv), patch.object(cli.matcher, "run", run), redirect_stdout(StringIO()) as stdout:
            cli.main()
        return stdout.getvalue()

    def test_scan_path_and_summary_publish_the_full_ranking(self):
        order = ["cafe4104", "cafe4102", "cafe4101", "cafe4103"]
        box = [0, 0, 1, 1]
        jacket = [.2, .3, .7, .6]
        person = {"box": box, "character": "", "regions": [{"box": jacket, "slot": "jacket", "kits": order[:3]}],
                  "rankings": {"jacket-0": {"ordered_kits": order}}}
        full = {"people": [person], "bundle": {"wardrobe_release": self.release_id}}

        def run(args):
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / self.report.name).write_text(json.dumps(full))

        self.assertEqual(self.scan(run), f"{self.report}\n")
        self.assertEqual(json.loads(self.report.read_text()), full)

        def overlapping_scan(args):
            run(args)
            self.report.write_text('{"people": []}')

        summary = json.loads(self.scan(overlapping_scan, "--summary-json"))
        self.assertEqual(summary, {
            "schema_version": 1, "gallery": self.release_id, "people": [{"box": box, "regions": [{
                "slot": "jacket", "box": jacket, "candidates": [
                    {"id": "cafe4104", "name": "Fern"}, {"id": "cafe4102", "name": "Coral"},
                    {"id": "cafe4101", "name": "Teal"}]}]}]})
        self.assertEqual(json.loads(self.report.read_text()), full)

    def test_blank_summary_and_failed_scan_preserve_last_successful_report(self):
        def blank(args):
            (args.output / self.report.name).write_text('{"people": []}')

        self.assertEqual(json.loads(self.scan(blank, "--summary-json")),
                         {"schema_version": 1, "gallery": self.release_id, "people": []})

        def failed(args):
            (args.output / self.report.name).write_text("partial")
            raise ValueError("Scan failed")

        with self.assertRaises(SystemExit) as error, redirect_stderr(StringIO()):
            self.scan(failed, "--summary-json")
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(self.report.read_text(), '{"people": []}')


if __name__ == "__main__":
    unittest.main()
