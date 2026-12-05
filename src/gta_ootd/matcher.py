"""Detect wearers and rank their visible pieces against a published MODA gallery."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .models import (MODA_PREPROCESS, MODA_REPO, MODA_REVISION, MODA_WEIGHTS_SHA256,
                            PUBLIC_DETECTOR_REPO, PUBLIC_DETECTOR_REVISION, PUBLIC_DETECTOR_WEIGHTS_SHA256)
from .slots import LABELS, box_overlap

DETECTOR_FILES = {
    "config.json": "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
    "preprocessor_config.json": "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "added_tokens.json": "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": PUBLIC_DETECTOR_WEIGHTS_SHA256,
}
MODA_FILE = "vision_encoder.safetensors"
# A shorter caption gives each piece fewer competing labels. Context words stay in
# the prompt even when their slots have no published kit. None marks a distractor.
PROMPTS = (
    (.45, {"jacket": "jacket", "tank top": "shirt", "shirt": "shirt", "jeans": "pants",
           "shorts": "pants", "shoes": "shoes"}),
    (.45, {"coat": "coat", "sweater": "sweater", "cardigan": "cardigan", "vest": "vest",
           "cape": "cape", "shirt": None, "tank top": None, "jacket": None}),
    (.45, {"shirt": None, "jacket": None, "jeans": None, "trousers": "pants", "skirt": "skirt",
           "dress": "one-piece", "jumpsuit": "one-piece", "footwear": "shoes"}),
    (.56, {"shirt": None, "jacket": None, "bodysuit": "one-piece", "swimsuit": "one-piece",
           "uniform": "outfit", "body armor": "armour", "parachute": "parachute"}),
    (.52, {"hair": "hair", "hat": "hat", "glasses": "glasses", "headphones": "headphones", "earrings": "earrings"}),
    (.52, {"belt": "belt", "scarf": "scarf", "handbag": "bag", "backpack": "bag",
           "jacket": None, "trousers": None, "face mask": "mask"}),
    (.52, {"earring": "earrings", "necklace": "necklace", "bracelet": "bracelet", "wristwatch": "watch", "ring": "rings"}),
    (.56, {"person": None, "face": None, "nose piercing": "piercing", "lipstick": "makeup",
           "tattoo": "tattoo", "beard": "facial-hair", "gold teeth": "grillz"}),
    (.56, {"hair": None, "dyed hair": "hair-colour", "beard": "facial-hair", "dyed beard": "facial-hair-colour", "face": None}),
)
# An open jacket can frame another top. Keep the whole wearer in view for its
# silhouette. A closer view of the torso gives a T-shirt more pixels.
UPPER_GARMENT_SEARCHES = (
    ("jacket", 1.0, {"open jacket": "jacket", "unbuttoned shirt": None, "t-shirt": None,
                     "tank top": None, "bare chest": None, "pants": None}),
    ("shirt", .70, {"jacket": None, "t-shirt": "shirt", "tank top": "shirt", "bare chest": None}),
)
PERSON_THRESHOLD = .45
CLOTHES = {"jacket", "shirt", "pants", "skirt", "one-piece", "vest", "coat", "sweater", "cape", "cardigan", "armour", "outfit"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return path


def checked_bytes(path, expected):
    from .gallery import read_public_file

    return read_public_file(path.parent, path.name, expected)


def detector_directory(models):
    return models / "grounding-dino-tiny" / PUBLIC_DETECTOR_REVISION


def moda_path(models):
    return models / "encoders" / MODA_REPO.replace("/", "--") / MODA_REVISION / MODA_FILE


def device_for(torch):
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def moda_pixels(image):
    import numpy as np
    from PIL import Image

    image = image.convert("RGBA")
    side = max(image.size)
    square = Image.new("RGB", (side, side), (128, 128, 128))
    square.paste(image, ((side-image.width)//2, (side-image.height)//2), image.getchannel("A"))
    rgb = square.resize((224, 224), Image.Resampling.BICUBIC)
    return np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / 127.5 - 1


def load_moda(models):
    import numpy as np
    from safetensors.torch import load
    import timm
    import torch

    model = timm.create_model("vit_base_patch16_siglip_224", pretrained=False, num_classes=0)
    state = load(checked_bytes(moda_path(models), MODA_WEIGHTS_SHA256))
    if not all(key.startswith("visual.trunk.") for key in state):
        raise ValueError("Unexpected MODA weight names")
    model.load_state_dict({k.removeprefix("visual.trunk."): v for k, v in state.items()}, strict=True)
    device = device_for(torch)
    model.eval().to(device)

    @torch.inference_mode()
    def encode(images):
        pixels = torch.from_numpy(np.stack([moda_pixels(image) for image in images])).to(device)
        return torch.nn.functional.normalize(model(pixels).float(), dim=-1).cpu().numpy()

    return encode, dict(repo=MODA_REPO, revision=MODA_REVISION, weights_sha256=MODA_WEIGHTS_SHA256,
                        preprocess=MODA_PREPROCESS, device=device, precision="float32")


@dataclass(frozen=True)
class Detection:
    slot: str
    term: str
    score: float
    box: tuple[int, int, int, int]


class Detector:
    def __init__(self, models):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        directory = detector_directory(models)
        for name, expected in DETECTOR_FILES.items():
            checked_file(directory / name, expected)
        self.device = device_for(torch)
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        model, loading = AutoModelForZeroShotObjectDetection.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True, output_loading_info=True)
        if any(loading.values()):
            raise ValueError("Grounding DINO weights did not load completely")
        self.model = model.eval().to(self.device)

    def detect(self, image, terms, threshold):
        import numpy as np
        from PIL import Image
        import torch

        caption = ". ".join(terms) + "."
        tokens = self.processor.tokenizer(caption, return_offsets_mapping=True)
        # Map the logits to actual phrase tokens. Function words and punctuation do not
        # constitute a detection. Averaging subwords keeps multiword prompts specific.
        positions = []
        start = 0
        for term in terms:
            end = start + len(term)
            indices = [i for i, (a, b) in enumerate(tokens["offset_mapping"]) if start <= a < b <= end]
            if not indices:
                raise ValueError(f"Missing grounding tokens for {term}")
            positions.append(indices)
            start = end + 2

        w, h = image.size
        scale = 800 / max(w, h)
        resized = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
        features = self.processor(images=resized, text=caption, do_resize=False, return_tensors="pt")
        if features.input_ids[0].tolist() != tokens["input_ids"]:
            raise ValueError("Grounding DINO prompt tokenization changed")
        with torch.inference_mode():
            output = self.model(**features.to(self.device))
            logits = output.logits[0].sigmoid().cpu().numpy()
            boxes = output.pred_boxes[0].cpu().numpy()
        scores = np.stack([logits[:, pos].mean(axis=1) for pos in positions], axis=1)
        names = list(terms)
        found = []
        for query in np.flatnonzero(scores.max(axis=1) >= threshold):
            label = int(scores[query].argmax())
            cx, cy, width, height = boxes[query]
            box = (max(0, math.floor((cx-width/2)*w)), max(0, math.floor((cy-height/2)*h)),
                   min(w, math.ceil((cx+width/2)*w)), min(h, math.ceil((cy+height/2)*h)))
            term = names[label]
            if terms[term] and box[2]-box[0] >= 3 and box[3]-box[1] >= 3:
                found.append(Detection(terms[term], term, float(scores[query, label]), box))
        return found


def load_gallery(path, expected):
    import numpy as np

    with np.load(BytesIO(checked_bytes(path, expected)), allow_pickle=False) as bank:
        kits, vectors, allowed, slots = (bank[k] for k in ("kits", "vectors", "allowed", "slot_names"))
    if (kits.ndim != 1 or kits.dtype.kind != "U" or not len(kits) or "" in kits or len(set(kits)) != len(kits)
            or vectors.shape != (len(kits), 768) or vectors.dtype != np.float32
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
            or slots.ndim != 1 or slots.dtype.kind != "U" or slots.tolist() != list(LABELS)
            or allowed.shape != (len(kits), len(slots)) or allowed.dtype != np.bool_):
        raise ValueError("Invalid public MODA gallery")
    return kits, vectors, {name: np.flatnonzero(column) for name, column in zip(slots, allowed.T, strict=True)}


def area(box):
    return (box[2]-box[0]) * (box[3]-box[1])


def normalized(box, size):
    return [v / dim for v, dim in zip(box, size * 2, strict=True)]


def wearers(image, detector):
    found = detector.detect(image, {"person": "person"}, PERSON_THRESHOLD)
    best = sorted(found, key=lambda row: -row.score * math.sqrt(area(row.box)))
    selected = []
    for item in best:
        if selected and (area(item.box) < area(selected[0]) * .2 or
                         any(box_overlap(item.box, previous) > .55 for previous in selected)):
            continue
        selected.append(item.box)
        if len(selected) == 2:
            break
    return sorted(selected)


def select_garments(pieces, candidates, active_slots):
    # Keep one crop per slot and suppress nearly identical crops across clothing slots.
    for hit in sorted(candidates, key=lambda row: (-row.score, row.box)):
        if hit.slot in pieces or hit.slot not in active_slots:
            continue
        if hit.slot in CLOTHES and any(other.slot in CLOTHES and box_overlap(hit.box, other.box) > .88
                                      for other in pieces.values()):
            continue
        pieces[hit.slot] = hit


def garment_boxes(subject, detector, active_slots):
    candidates = []
    for threshold, group in PROMPTS:
        if any(slot in active_slots for slot in group.values()):
            candidates.extend(detector.detect(subject, group, threshold))
    pieces = {}
    select_garments(pieces, candidates, active_slots)

    fallback = []
    for slot, height_fraction, terms in UPPER_GARMENT_SEARCHES:
        if slot not in active_slots or slot in pieces:
            continue
        height = max(1, round(subject.height * height_fraction))
        view = subject if height == subject.height else subject.crop((0, 0, subject.width, height))
        for hit in detector.detect(view, terms, .45):
            # A neighbouring wearer's top can appear at the edge of this crop.
            if hit.box[0] <= subject.width / 2 <= hit.box[2]:
                fallback.append(hit)
    select_garments(pieces, fallback, active_slots)
    return list(pieces.values())


def match_people(image, detector, gallery, encode):
    import numpy as np

    kits, vectors, pools = gallery
    active_slots = {slot for slot, pool in pools.items() if pool.size}
    people = []
    for person_box in wearers(image, detector):
        subject = image.crop(person_box)
        detections = garment_boxes(subject, detector, active_slots)
        regions, rankings = [], {}
        for start in range(0, len(detections), 16):
            batch = detections[start:start+16]
            queries = encode([subject.crop(hit.box) for hit in batch])
            if not np.allclose(np.linalg.norm(queries, axis=1), 1, atol=1e-4):
                raise ValueError("Invalid MODA query vector")
            for hit, query in zip(batch, queries, strict=True):
                eligible = pools[hit.slot]
                similarities = vectors[eligible] @ query
                order = np.argsort(-similarities, kind="stable")
                ordered = kits[eligible[order]].tolist()
                scores = similarities[order[:5]].tolist()
                region_id = f"{hit.slot}-0"
                box = tuple(v + origin for v, origin in zip(hit.box, person_box[:2]*2, strict=True))
                regions.append(dict(id=region_id, slot=hit.slot, box=normalized(box, image.size), kits=ordered[:3],
                                    evidence=dict(scores=dict(zip(ordered[:3], scores[:3], strict=True)),
                                                  grounding=hit.score, layer=None, fusion=False,
                                                  body_y=(hit.box[1]+hit.box[3]) / (2*subject.height),
                                                  body_area=area(box)/area(person_box))))
                rankings[region_id] = dict(slot=hit.slot, source_slot=hit.slot, detector_term=hit.term,
                                           detector_score=hit.score, box_px=box, person_box_px=person_box,
                                           image_size=image.size, search_wardrobe="both", character="",
                                           ordered_kits=ordered, top_scores=scores, ranker="MODA-Fashion-Vision",
                                           score_recipe="RGB crop cosine")
        people.append(dict(character="", box=normalized(person_box, image.size), regions=regions, rankings=rankings))
    return people


def run(args):
    import torch
    from PIL import Image, ImageOps

    for supplied in (args.gallery_sha256, args.catalogue_sha256, args.release_id):
        if not re.fullmatch("[0-9a-f]{64}", supplied):
            raise ValueError("Expected a SHA-256 release or artifact identity")
    gallery = load_gallery(args.gallery, args.gallery_sha256)
    torch.set_num_threads(4)
    detector = Detector(args.models)
    encode, retrieval = load_moda(args.models)
    if args.check:
        return
    with args.image.open("rb") as stream:
        input_sha256 = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with Image.open(stream) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
    people = match_people(image, detector, gallery, encode)
    result = dict(input=dict(input_sha256=input_sha256, rgb_sha256=sha256(image.tobytes()).hexdigest(),
                             oriented_size=image.size), people=people,
                  bundle=dict(wardrobe_release=args.release_id, catalogue_sha256=args.catalogue_sha256,
                              index_sha256=args.gallery_sha256, wardrobe_policy="both", people_limit=2,
                              gallery=dict(sha256=args.gallery_sha256, model=MODA_REPO,
                                           revision=MODA_REVISION, weights_sha256=MODA_WEIGHTS_SHA256),
                              retrieval=retrieval, detector=dict(repo=PUBLIC_DETECTOR_REPO, revision=PUBLIC_DETECTOR_REVISION),
                              model_files=dict(detector=DETECTOR_FILES, retrieval={MODA_FILE: MODA_WEIGHTS_SHA256}),
                              method_sha256={"match_public_pip": digest(Path(__file__))}))
    args.output.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output, mode="w", delete=False) as temp:
        tmp = Path(temp.name)
        try:
            json.dump(result, temp, allow_nan=False)
            temp.flush()
            tmp.replace(args.output / "public-match.json")
        finally:
            tmp.unlink(missing_ok=True)
