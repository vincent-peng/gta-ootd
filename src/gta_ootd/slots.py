"""Garment slots shared by the detector and operator-supplied wardrobes."""
# Keep the public slot stable across parser labels and model versions.
LABELS = {
    "jacket": "Jacket", "shirt": "Shirt / top", "vest": "Vest", "sweater": "Sweater",
    "cardigan": "Cardigan", "coat": "Coat", "cape": "Cape", "pants": "Pants / shorts",
    "skirt": "Skirt", "one-piece": "One-piece", "shoes": "Shoes", "hat": "Headwear",
    "glasses": "Glasses", "scarf": "Scarf", "earrings": "Earrings", "necklace": "Necklace",
    "rings": "Rings", "bracelet": "Bracelet", "watch": "Watch", "belt": "Belt",
    "bag": "Bag", "hair": "Hair", "hair-colour": "Hair colour",
    "facial-hair": "Facial hair", "facial-hair-colour": "Facial hair colour",
    "mask": "Mask", "headphones": "Headphones", "tattoo": "Tattoo", "makeup": "Makeup",
    "piercing": "Piercing", "grillz": "Grillz", "armour": "Body armour",
    "parachute": "Parachute", "outfit": "Outfit set", "other": "Other piece",
}


def box_overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    if not intersection:
        return 0
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union
