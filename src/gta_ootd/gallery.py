"""Verify the public catalogue and its optional reviewed MODA gallery."""
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sqlite3
import stat
from typing import Annotated, Literal
from zipfile import BadZipFile

from pydantic import AnyUrl, BaseModel, Field, StringConstraints, UrlConstraints, ValidationError, field_validator

from .catalogue import read_items
from .models import (MODA_PREPROCESS, MODA_REPO, MODA_REVISION, MODA_WEIGHTS_SHA256, PUBLIC_DETECTOR_REPO,
                        PUBLIC_DETECTOR_REVISION, PUBLIC_DETECTOR_WEIGHTS_SHA256, public_parser_sha256)
from .slots import LABELS

Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PublicCredit(BaseModel, extra="forbid"):
    label: Description
    url: Annotated[AnyUrl, UrlConstraints(allowed_schemes=["https"], host_required=True)] | None = None

    @field_validator("url")
    @classmethod
    def public_link(cls, value):
        if value and (value.username or value.password):
            raise ValueError("Use a public HTTPS URL without credentials.")
        return value


class DisplayReview(BaseModel, extra="forbid"):
    scope: Literal["public-display"]
    catalogue_sha256: Digest
    evidence_sha256: Digest
    sources: list[Description] = Field(min_length=1)
    reviewed_by: Description
    reviewed_on: date
    credits: list[PublicCredit] = Field(default_factory=list)


class PublicManifest(BaseModel):
    schema_version: Literal[1] = Field(alias="schema")
    outputs: dict[str, Digest]
    public_display: DisplayReview


class Reference(BaseModel, extra="forbid"):
    kit: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{8}$")]
    file: Description
    sha256: Digest
    source: Description

    @field_validator("file")
    @classmethod
    def flat_filename(cls, name):
        if name in {".", ".."} or Path(name).name != name or "\\" in name:
            raise ValueError("Use a filename directly inside the reviewed input directory.")
        return name


class MatchReview(BaseModel, extra="forbid"):
    scope: Literal["public-matching"]
    catalogue_sha256: Digest
    evidence_sha256: Digest
    reviewed_by: Description
    reviewed_on: date
    references: list[Reference] = Field(min_length=1)

    def reviewed_kits(self, catalogue):
        kits = [r.kit for r in self.references]
        if len(set(kits)) != len(kits) or not set(kits) <= catalogue.items.keys():
            raise ValueError("Public matching references must identify distinct kits in the reviewed catalogue.")
        eligible = set().union(*catalogue.pools.values())
        if not set(kits) <= eligible:
            raise ValueError("Assign each reviewed item to at least one garment slot in item_slots.")
        return kits


class PublicParser(BaseModel, extra="forbid"):
    model: str
    revision: str
    weights_sha256: Digest
    method_sha256: Digest

    @classmethod
    def installed(cls):
        return cls(model=PUBLIC_DETECTOR_REPO, revision=PUBLIC_DETECTOR_REVISION,
                   weights_sha256=PUBLIC_DETECTOR_WEIGHTS_SHA256, method_sha256=public_parser_sha256())


class PublicPipManifest(BaseModel, extra="forbid"):
    schema_version: Literal[1] = Field(alias="schema")
    review: MatchReview
    model: str
    revision: str
    weights_sha256: Digest
    preprocess: str
    parser: PublicParser
    gallery_sha256: Digest


@dataclass(frozen=True)
class PublicPipRelease:
    release_id: str
    catalogue_sha256: str
    gallery_sha256: str
    gallery_path: Path
    parser_sha256: str


def parse_document(model, data, name):
    try:
        return model.model_validate_json(data)
    except ValidationError as error:
        fields = ", ".join(".".join(map(str, field["loc"])) or name for field in error.errors())
        raise ValueError(f"Invalid fields in {name}: {fields}. See the wardrobe format in the README.") from None


def public_directory(path: Path | None):
    if path is None or not path.is_dir():
        raise ValueError("Supply a directory containing a reviewed wardrobe.")
    return path.resolve()


def read_public_file(folder, name, expected_sha256=None):
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("Use a file directly inside the public bundle.")
    try:
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        finally:
            os.close(directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError(f"Expected a regular file {name}.")
            data = stream.read()
    except OSError as error:
        raise ValueError(f"Public release requires the regular file {name} inside {folder}.") from error
    if expected_sha256 and sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"{name} differs from the SHA-256 in its review.")
    return data


def public_catalogue(path: Path | None):
    folder = public_directory(path)
    manifest = parse_document(PublicManifest, read_public_file(folder, "release.json"), "release.json")
    review = manifest.public_display
    if manifest.outputs != {"catalogue.sqlite": review.catalogue_sha256}:
        raise ValueError("Provide a matching-only catalogue with catalogue.sqlite as its sole output.")
    evidence = read_public_file(folder, "public-display-evidence.txt")
    if not evidence.strip() or sha256(evidence).hexdigest() != review.evidence_sha256:
        raise ValueError("Public-display evidence is empty or its SHA-256 differs from the review.")
    data = read_public_file(folder, "catalogue.sqlite", review.catalogue_sha256)
    try:
        catalogue = read_items(data)
    except sqlite3.DatabaseError as error:
        raise ValueError(f"Cannot read the reviewed wardrobe: {error}") from None
    return review.catalogue_sha256, catalogue


def validate_vectors(vectors, count):
    import numpy as np

    if (vectors.shape != (count, 768) or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=1e-4)):
        raise ValueError("Expected one normalized float32 MODA vector per gallery row.")


def validate_public_gallery(data, kits, catalogue):
    import numpy as np

    try:
        with np.load(BytesIO(data), allow_pickle=False) as gallery:
            members = ["allowed", "kits", "slot_names", "vectors"]
            if sorted(gallery.files) not in (members, sorted([*members, "jacket_fronts"])):
                raise ValueError("Invalid public gallery arrays.")
            ids, slots = gallery["kits"], gallery["slot_names"]
            if (ids.dtype.kind != "U" or ids.tolist() != kits
                    or slots.dtype.kind != "U" or slots.tolist() != list(LABELS)):
                raise ValueError("Public gallery kit or slot order differs from the matching review.")
            allowed = gallery["allowed"]
            expected = [[kit in catalogue.pools[slot] for slot in LABELS] for kit in kits]
            if allowed.dtype != np.bool_ or not np.array_equal(allowed, expected):
                raise ValueError("Public gallery slot masks differ from the reviewed catalogue.")
            validate_vectors(gallery["vectors"], len(kits))
            if "jacket_fronts" in gallery.files:
                validate_vectors(gallery["jacket_fronts"], sum(kit in catalogue.pools["jacket"] for kit in kits))
    except (BadZipFile, OSError, EOFError, TypeError) as error:
        raise ValueError("Invalid public gallery NPZ.") from error


def public_pip_release(path: Path, *, snapshot=None, expected_release_id=None) -> PublicPipRelease | None:
    folder = public_directory(path)
    digest, catalogue = snapshot if snapshot is not None else public_catalogue(folder)
    name = "public-pip.json"
    try:
        (folder / name).lstat()
    except FileNotFoundError:
        return None
    data = read_public_file(folder, name)
    release_id = sha256(data).hexdigest()
    if expected_release_id is not None and release_id != expected_release_id:
        raise ValueError("The pinned digest differs from the reviewed wardrobe release.")
    manifest = parse_document(PublicPipManifest, data, name)
    if (manifest.model, manifest.revision, manifest.weights_sha256, manifest.preprocess) != (
        MODA_REPO, MODA_REVISION, MODA_WEIGHTS_SHA256, MODA_PREPROCESS
    ):
        raise ValueError("Public matching requires the pinned frozen MODA encoder and preprocessing.")
    if manifest.parser != PublicParser.installed():
        raise ValueError("Public matching review specifies a different detector or parser method.")
    review = manifest.review
    if digest != review.catalogue_sha256:
        raise ValueError("Public matching review names a different catalogue.")
    kits = review.reviewed_kits(catalogue)
    evidence = read_public_file(folder, f"public-pip-{review.evidence_sha256}.txt", review.evidence_sha256)
    if not evidence.strip():
        raise ValueError("Public matching requires nonempty permission evidence.")
    gallery_name = f"public-pip-{manifest.gallery_sha256}.npz"
    validate_public_gallery(read_public_file(folder, gallery_name, manifest.gallery_sha256), kits, catalogue)
    return PublicPipRelease(release_id, digest, manifest.gallery_sha256, folder / gallery_name,
                            manifest.parser.method_sha256)
