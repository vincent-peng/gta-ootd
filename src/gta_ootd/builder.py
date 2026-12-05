"""Build a frozen MODA gallery from the originals listed in a public matching review."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps

from .models import MODA_PREPROCESS, MODA_REPO, MODA_REVISION, MODA_WEIGHTS_SHA256
from .matcher import jacket_front
from .gallery import (MatchReview, PublicParser, parse_document, public_catalogue, public_directory,
                                  read_public_file, validate_public_gallery)
from .slots import LABELS


def publish_file(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def build_gallery(bundle, inputs, load_encoder):
    folder, inputs = public_directory(bundle), public_directory(inputs)
    if inputs.is_relative_to(folder):
        raise ValueError("Keep original reference images outside the deployed bundle.")
    digest, catalogue = public_catalogue(folder)
    review = parse_document(MatchReview, read_public_file(inputs, "review.json"), "review.json")
    if digest != review.catalogue_sha256:
        raise ValueError("Public matching review names a different catalogue.")
    kits = review.reviewed_kits(catalogue)
    evidence = read_public_file(inputs, "evidence.txt", review.evidence_sha256)
    if not evidence.strip():
        raise ValueError("Supply the permission record for the reviewed public matching references.")

    encode = load_encoder()
    batches = []
    front_batches = []
    for start in range(0, len(kits), 16):
        images = []
        refs = review.references[start:start + 16]
        for ref in refs:
            # Hash the exact bytes decoded, including when a source file is replaced mid-build.
            data = read_public_file(inputs, ref.file, ref.sha256)
            with Image.open(BytesIO(data)) as source:
                images.append(ImageOps.exif_transpose(source).convert("RGBA"))
        batches.append(encode(images))
        fronts = [jacket_front(image, reference=True) for image, ref in zip(images, refs, strict=True)
                  if ref.kit in catalogue.pools["jacket"]]
        if fronts:
            front_batches.append(encode(fronts))
    gallery = BytesIO()
    allowed = [[kit in catalogue.pools[slot] for slot in LABELS] for kit in kits]
    extra = {"jacket_fronts": np.concatenate(front_batches)} if front_batches else {}
    np.savez(gallery, kits=kits, vectors=np.concatenate(batches), allowed=allowed, slot_names=list(LABELS), **extra)
    blob = gallery.getvalue()
    validate_public_gallery(blob, kits, catalogue)
    gallery_sha = sha256(blob).hexdigest()
    manifest = {"schema": 1, "review": review.model_dump(mode="json"), "model": MODA_REPO,
                "revision": MODA_REVISION, "weights_sha256": MODA_WEIGHTS_SHA256,
                "preprocess": MODA_PREPROCESS, "gallery_sha256": gallery_sha, "parser": PublicParser.installed().model_dump()}
    document = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    publish_file(folder / f"public-pip-{review.evidence_sha256}.txt", evidence)
    publish_file(folder / f"public-pip-{gallery_sha}.npz", blob)
    publish_file(folder / "public-pip.json", document)
    return sha256(document).hexdigest()
