# gta-ootd

`gta-ootd` is the working name for Pip, a local outfit matcher for GTA communities. Give it a screenshot or a crop of a garment and it suggests up to three items from your own wardrobe. The item IDs can go straight into your site or bot. The included example draws three fictional jackets from scratch.

## Install and check

Use Python 3.12 and uv. The file reader uses POSIX filesystem operations. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
git clone https://github.com/vincent-peng/gta-ootd.git
cd gta-ootd
uv sync --locked --python 3.12
uv run --locked python -m unittest discover -s tests
```

The tests use generated pixels and run before any model download. For inference, fetch the pinned model files once. The weights total about 875 MB, in addition to the Python packages. The default model directory is `.work/models`. [Model sources and licences](MODELS.md)

```sh
uv run --locked gta-ootd fetch-models
```

If the model download stalls, retry over HTTPS with the Xet transfer backend disabled. The command verifies the downloaded files against the same pinned SHA-256 digests.

```sh
HF_HUB_DISABLE_XET=1 uv run --locked gta-ootd fetch-models
```

## Match a jacket

Create a fresh example wardrobe, build its gallery and look up a separately rendered crop.

```sh
uv run --locked python examples/studio.py .work/studio
uv run --locked gta-ootd build .work/studio/wardrobe .work/studio/references
uv run --locked gta-ootd check .work/studio/wardrobe
uv run --locked gta-ootd lookup .work/studio/wardrobe jacket .work/studio/jacket-crop.png
```

The first entry in `candidates` should be `cafe4101`, **Teal Studio Jacket**. The remaining entries are alternatives. The JSON also includes the gallery digest so you can identify the version that produced the suggestions. Use a new example directory for a second run.

## Scan a screenshot

This command exercises the full detector with a blank image. Open `.work/result/public-match.json` and check that `people` is an empty list.

```sh
uv run --locked gta-ootd scan .work/studio/wardrobe .work/studio/empty.png .work/result
```

To scan your own outfit, set `wardrobe` to a built wardrobe containing the pictured jacket and `photo` to a screenshot you have permission to process. This prints the first jacket ID for each detected wearer. Compare it with the ID in your wardrobe.

```sh
wardrobe=.work/my-wardrobe
photo=.work/outfit.jpg
uv run --locked gta-ootd scan "$wardrobe" "$photo" .work/result &&
uv run --locked python - <<'PY'
import json
from pathlib import Path

people = json.loads(Path(".work/result/public-match.json").read_text())["people"]
if not people:
    print("No wearer detected.")
for number, person in enumerate(people, start=1):
    jacket_ids = next((r["kits"] for r in person["regions"] if r["slot"] == "jacket"), [])
    print(f"Wearer {number}", jacket_ids[0] if jacket_ids else "no jacket match")
PY
```

Each garment region has a box and up to three ranked IDs in `kits`. Box coordinates range from zero to one on the EXIF-oriented image. Small details, overlapping clothes and similar colours can yield a wrong suggestion. An absent item can still have a close neighbour. Let the player choose an item or leave it unresolved.

For jackets, Pip first compares the whole garment against every eligible reference. It also compares jacket fronts for up to 64 of the closest items. A close front match can enter the three suggestions, with the whole-jacket winner first. For a faint shirt detection, Pip checks whether the full wearer and a closer torso view agree on its location.

## Bring your own wardrobe

Use two SQLite tables in `catalogue.sqlite`. Each row in `items(internal_id, name)` gives an item an eight-character lowercase hexadecimal ID and a display name. Each row in `item_slots(internal_id, slot)` assigns it to a garment slot. For example, the demo pairs `cafe4101` with `jacket`. You can assign an item to more than one slot. Every item indexed for matching needs at least one assignment. Run `uv run --locked gta-ootd lookup --help` to see the supported slots.

The wardrobe directory also holds a display review in `release.json` and its evidence file. The reference directory holds one image per pictured item, a `review.json` listing the source and image digest for each ID, and the evidence for the intended matching use. The example generator creates both tables and calculates the digests. Supply your own review and evidence for your collection. [Example generator](examples/studio.py)

Build and check each new gallery before using it. The gallery records the digest of the matcher code, so rerun `build` with your reviewed references and then `check` after a matcher change. Keep reference originals, private evidence and query outputs in operator-controlled storage. The derived gallery needs its own permission before distribution. To use a different model directory, place `--models DIRECTORY` before the subcommand on each invocation. Run `uv run --locked gta-ootd --help` for all commands.

## Licences

The MIT licence covers the Pip engine, CLI, tests, documentation and the complete `examples/studio.py` generator. Commercial use is permitted. Include the copyright and permission notice with copies or substantial portions of the software. [MIT licence](LICENSE)

Vincent Peng dedicates the original Teal, Coral and Ochre Studio Jacket designs, their three reference PNGs, `jacket-crop.png`, `empty.png`, and the `items` and `item_slots` rows for `cafe4101`, `cafe4102` and `cafe4103` to the public under CC0 1.0 Universal, to the extent of the rights he holds. You may copy these materials directly from the script or use its generated files. You may adapt them, display them, and build and share matching galleries with them, including commercially. Attribution is optional. [CC0 legal text](LICENSES/CC0-1.0.txt)

Model files and Python dependencies retain their upstream terms. Operators supply their own permissions for catalogue display, reference-image matching, screenshot processing and redistribution of galleries built from their collections. [Model sources and licences](MODELS.md)
