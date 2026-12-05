"""Command line interface for building, checking, and querying a local wardrobe."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import builder, gallery, matcher
from .models import MODA_REVISION, PUBLIC_DETECTOR_REPO, PUBLIC_DETECTOR_REVISION, MODA_REPO


def fetch_models(folder):
    from huggingface_hub import hf_hub_download

    for name, expected in matcher.DETECTOR_FILES.items():
        path = hf_hub_download(PUBLIC_DETECTOR_REPO, name, revision=PUBLIC_DETECTOR_REVISION,
                               local_dir=matcher.detector_directory(folder), token=False)
        matcher.checked_file(Path(path), expected)
    path = hf_hub_download(MODA_REPO, matcher.MODA_FILE, revision=MODA_REVISION,
                           local_dir=matcher.moda_path(folder).parent, token=False)
    matcher.checked_file(Path(path), matcher.MODA_WEIGHTS_SHA256)


def lookup(args, release, catalogue):
    from PIL import Image, ImageOps

    (kits, vectors, pools), fronts = matcher.load_gallery_views(release.gallery_path, release.gallery_sha256)
    pool = pools[args.slot]
    candidates = []
    if len(pool):
        encode, _ = matcher.load_moda(args.models)
        with Image.open(args.image) as image:
            crop = ImageOps.exif_transpose(image).convert("RGBA")
        query, = encode([crop])
        order, _ = matcher.rank_crop(crop, query, vectors[pool], fronts if args.slot == "jacket" else None, encode)
        for position in order[:3]:
            kit = str(kits[pool[position]])
            candidates.append({"id": kit, "name": catalogue.items[kit]})
    print(json.dumps({"slot": args.slot, "candidates": candidates, "gallery": release.release_id}, indent=2))


def scan_summary(args, catalogue):
    args.output.mkdir(parents=True, exist_ok=True)
    published_report = args.output / "public-match.json"
    with TemporaryDirectory(dir=args.output) as scan_directory:
        scan_args = argparse.Namespace(**vars(args))
        scan_args.output = Path(scan_directory)
        matcher.run(scan_args)
        scan_report = scan_args.output / published_report.name
        with scan_report.open(encoding="utf-8") as stream:
            detected_people = json.load(stream)["people"]
        people = []
        for person in detected_people:
            regions = []
            for region in person["regions"]:
                candidates = [{"id": kit, "name": catalogue.items[kit]} for kit in region["kits"][:3]]
                regions.append({"slot": region["slot"], "box": region["box"], "candidates": candidates})
            people.append({"box": person["box"], "regions": regions})
        summary = json.dumps({"schema_version": 1, "gallery": args.release_id, "people": people})
        scan_report.replace(published_report)
    print(summary)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, default=Path(".work/models"), help="Directory for the pinned model files")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch-models", help="Download and verify both public checkpoints")
    build = commands.add_parser("build", help="Build a gallery from a reviewed wardrobe and its reference images")
    build.add_argument("bundle", type=Path)
    build.add_argument("references", type=Path)
    check = commands.add_parser("check", help="Validate the complete gallery and print its release digest")
    check.add_argument("bundle", type=Path)
    crop = commands.add_parser("lookup", help="Rank a cropped garment against one slot")
    crop.add_argument("bundle", type=Path)
    crop.add_argument("slot", choices=matcher.LABELS)
    crop.add_argument("image", type=Path)
    scan = commands.add_parser("scan", help="Detect garments in a local image and write public-match.json")
    scan.add_argument("bundle", type=Path)
    scan.add_argument("image", type=Path)
    scan.add_argument("output", type=Path)
    scan.add_argument("--summary-json", action="store_true",
                      help="Print wearer and garment boxes and up to three named candidates per region as JSON")
    args = cli.parse_args()
    try:
        if args.command == "fetch-models":
            fetch_models(args.models)
            return
        os.environ["HF_HUB_OFFLINE"] = "1"
        if args.command == "build":
            release = builder.build_gallery(args.bundle, args.references, lambda: matcher.load_moda(args.models)[0])
            print(f"Built gallery {release}")
            return
        snapshot = gallery.public_catalogue(args.bundle)
        release = gallery.public_pip_release(args.bundle, snapshot=snapshot)
        if release is None:
            raise ValueError("Build the gallery before checking or scanning it.")
        if args.command == "check":
            print(f"Verified gallery {release.release_id}")
            return
        if args.command == "lookup":
            lookup(args, release, snapshot[1])
            return
        args.gallery = release.gallery_path
        args.release_id = release.release_id
        args.catalogue_sha256 = release.catalogue_sha256
        args.gallery_sha256 = release.gallery_sha256
        args.check = False
        if args.summary_json:
            scan_summary(args, snapshot[1])
            return
        matcher.run(args)
        print(args.output / "public-match.json")
    except (OSError, ValueError) as error:
        cli.exit(1, f"{error}\n")
