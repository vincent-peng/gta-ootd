"""Regression checks for public crop, geometry and pool boundaries."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from gta_ootd.matcher import Detection, LABELS, digest, garment_boxes, load_gallery, match_people, moda_pixels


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
                        self.assertEqual(threshold, .45)
                        self.assertIsNone(terms["bare chest"])
                        self.assertEqual(view.size, (40, 70))
                        self.assertEqual(view.tobytes(), subject.crop((0, 0, 40, 70)).tobytes())
                        return [shirt]
                    return []

                self.assertEqual(garment_boxes(subject, Mock(detect=detect), {"shirt", "coat"}), primary or [shirt])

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


if __name__ == "__main__":
    unittest.main()
