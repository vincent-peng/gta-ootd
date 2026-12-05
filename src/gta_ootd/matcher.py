"""Detect wearers and rank their visible pieces against a published MODA gallery."""
from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .gallery import validate_vectors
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
OPEN_JACKET = {"open jacket": "jacket", "unbuttoned shirt": None, "t-shirt": None,
               "tank top": None, "bare chest": None, "pants": None}
TORSO_TOP = {"jacket": None, "t-shirt": "shirt", "tank top": "shirt", "bare chest": None}
SHIRT_SUPPORT_THRESHOLD = .40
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
    torso_score: float | None = None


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


def load_gallery_views(path, expected):
    import numpy as np

    with np.load(BytesIO(checked_bytes(path, expected)), allow_pickle=False) as bank:
        kits, vectors, allowed, slots = (bank[k] for k in ("kits", "vectors", "allowed", "slot_names"))
        fronts = bank["jacket_fronts"] if "jacket_fronts" in bank.files else None
    if (kits.ndim != 1 or kits.dtype.kind != "U" or not len(kits) or "" in kits or len(set(kits)) != len(kits)
            or slots.ndim != 1 or slots.dtype.kind != "U" or slots.tolist() != list(LABELS)
            or allowed.shape != (len(kits), len(slots)) or allowed.dtype != np.bool_):
        raise ValueError("Invalid public MODA gallery")
    pools = {name: np.flatnonzero(column) for name, column in zip(slots, allowed.T, strict=True)}
    validate_vectors(vectors, len(kits))
    if fronts is not None:
        validate_vectors(fronts, len(pools["jacket"]))
    return (kits, vectors, pools), fronts


def load_gallery(path, expected):
    gallery, _ = load_gallery_views(path, expected)
    return gallery


def jacket_front(image, *, reference):
    # Catalogue renders often have outstretched sleeves and transparent margins.
    # The wearer crop usually has the arms closer to the torso.
    if "A" in image.getbands() and (bounds := image.getchannel("A").getbbox()):
        image = image.crop(bounds)
    inset = min(round(image.width / (3 if reference else 6)), (image.width-1)//2)
    return image.crop((inset, 0, image.width-inset, image.height))


def rank_crop(crop, query, vectors, jacket_fronts, encode):
    import numpy as np

    scores = vectors @ query
    order = np.argsort(-scores, kind="stable")
    if jacket_fronts is not None and len(order) > 1:
        front, = encode([jacket_front(crop, reference=False)])
        if not np.isclose(np.linalg.norm(front), 1, atol=1e-4):
            raise ValueError("Invalid MODA jacket front vector")
        shortlist = order[:64]
        detail = jacket_fronts[shortlist] @ front
        # Compare distances from each view's best match. Stable ties keep the
        # whole-jacket winner first while either view can contribute alternatives.
        best = scores[shortlist[0]]
        scores[shortlist] = np.maximum(scores[shortlist], best + (detail - detail.max()))
        order[:len(shortlist)] = shortlist[np.argsort(-scores[shortlist], kind="stable")]
    return order, scores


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


def centered_hits(view, detector, terms, threshold):
    return [hit for hit in detector.detect(view, terms, threshold)
            if hit.box[0] <= view.width / 2 <= hit.box[2]]


def corroborated_shirt(subject, detector, torso, torso_hits, pieces):
    # Compare in the shared field of view. A shirt can extend below the torso crop.
    full = centered_hits(subject, detector, TORSO_TOP, SHIRT_SUPPORT_THRESHOLD)
    for hit in sorted(full, key=lambda row: (-row.score, row.box)):
        left, top, right, bottom = hit.box
        visible = (left, top, right, min(bottom, torso.height))
        if visible[3] <= top:
            continue
        supporting = [h.score for h in torso_hits if box_overlap(visible, h.box) >= .75]
        if not supporting:
            continue
        if any(p.slot in CLOTHES and p.slot != "one-piece" and box_overlap(hit.box, p.box) > .88
               for p in pieces.values()):
            continue
        return Detection(hit.slot, hit.term, hit.score, hit.box, torso_score=max(supporting))
    return None


def garment_boxes(subject, detector, active_slots):
    candidates = []
    for threshold, group in PROMPTS:
        if any(slot in active_slots for slot in group.values()):
            candidates.extend(detector.detect(subject, group, threshold))
    pieces = {}
    select_garments(pieces, candidates, active_slots)

    fallback = []
    if "jacket" in active_slots and "jacket" not in pieces:
        fallback.extend(centered_hits(subject, detector, OPEN_JACKET, .45))
    torso_hits = []
    if "shirt" in active_slots and "shirt" not in pieces:
        torso = subject.crop((0, 0, subject.width, max(1, round(subject.height * .70))))
        torso_hits = centered_hits(torso, detector, TORSO_TOP, SHIRT_SUPPORT_THRESHOLD)
        fallback.extend(hit for hit in torso_hits if hit.score >= .45)
    select_garments(pieces, fallback, active_slots)
    if torso_hits and "shirt" not in pieces and torso.height < subject.height:
        shirt = corroborated_shirt(subject, detector, torso, torso_hits, pieces)
        if shirt is not None:
            pieces["shirt"] = shirt
    return list(pieces.values())


def match_people(image, detector, gallery, encode, jacket_fronts=None):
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
            crops = [subject.crop(hit.box) for hit in batch]
            queries = encode(crops)
            if not np.allclose(np.linalg.norm(queries, axis=1), 1, atol=1e-4):
                raise ValueError("Invalid MODA query vector")
            for hit, crop, query in zip(batch, crops, queries, strict=True):
                eligible = pools[hit.slot]
                fronts = jacket_fronts if hit.slot == "jacket" else None
                order, similarities = rank_crop(crop, query, vectors[eligible], fronts, encode)
                fused = fronts is not None and len(eligible) > 1
                ordered = kits[eligible[order]].tolist()
                scores = similarities[order[:5]].tolist()
                region_id = f"{hit.slot}-0"
                box = tuple(v + origin for v, origin in zip(hit.box, person_box[:2]*2, strict=True))
                regions.append(dict(id=region_id, slot=hit.slot, box=normalized(box, image.size), kits=ordered[:3],
                                    evidence=dict(scores=dict(zip(ordered[:3], scores[:3], strict=True)),
                                                  grounding=hit.score, layer=None, fusion=fused,
                                                  body_y=(hit.box[1]+hit.box[3]) / (2*subject.height),
                                                  body_area=area(box)/area(person_box))))
                rankings[region_id] = dict(slot=hit.slot, source_slot=hit.slot, detector_term=hit.term,
                                           detector_score=hit.score, box_px=box, person_box_px=person_box,
                                           image_size=image.size, search_wardrobe="both", character="",
                                           ordered_kits=ordered, top_scores=scores, ranker="MODA-Fashion-Vision",
                                           score_recipe="whole and front cosine, relative to each shortlist maximum"
                                           if fused else "RGB crop cosine")
                if hit.torso_score is not None:
                    rankings[region_id]["torso_grounding"] = hit.torso_score
        # A close-up can make a tee look like a jumpsuit. If both detections
        # describe the same pixels, compare the best wardrobe match in each slot.
        shirt, suit = rankings.get("shirt-0"), rankings.get("one-piece-0")
        if (shirt and "torso_grounding" in shirt and suit and box_overlap(shirt["box_px"], suit["box_px"]) > .88):
            loser = "one-piece-0" if shirt["top_scores"][0] > suit["top_scores"][0] else "shirt-0"
            del rankings[loser]
            regions = [region for region in regions if region["id"] != loser]
        people.append(dict(character="", box=normalized(person_box, image.size), regions=regions, rankings=rankings))
    return people


def run(args):
    import torch
    from PIL import Image, ImageOps

    for supplied in (args.gallery_sha256, args.catalogue_sha256, args.release_id):
        if not re.fullmatch("[0-9a-f]{64}", supplied):
            raise ValueError("Expected a SHA-256 release or artifact identity")
    gallery, jacket_fronts = load_gallery_views(args.gallery, args.gallery_sha256)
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
    people = match_people(image, detector, gallery, encode, jacket_fronts)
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
