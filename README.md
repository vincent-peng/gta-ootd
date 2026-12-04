# gta-ootd

`gta-ootd` is the working name for Pip, a local outfit matcher for GTA communities. Give it a screenshot or a crop of a garment and it suggests up to three items from your own wardrobe. The item IDs can go straight into your site or bot. The included example draws three fictional jackets from scratch.

## Install and check

Use Python 3.12 and uv. Run these commands from the root of your checkout. The file reader uses POSIX filesystem operations. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked --python 3.12
uv run --locked python -m unittest discover -s tests
```

The tests use generated pixels and run before any model download. For inference, fetch the pinned model files once. The weights total about 875 MB, in addition to the Python packages. The default model directory is `.work/models`. [Model sources and licences](MODELS.md)

```sh
uv run --locked gta-ootd fetch-models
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

Substitute a local screenshot you have permission to process and a wardrobe that contains the pictured clothing. Each detected wearer has garment regions, boxes and ranked item IDs. Box coordinates range from zero to one on the EXIF-oriented image. Small details, overlapping clothes and similar colours can yield a wrong suggestion. An absent item can still have a close neighbour. Let the player choose an item or leave it unresolved.

## Bring your own wardrobe

Use two SQLite tables in `catalogue.sqlite`. Each row in `items(internal_id, name)` gives an item an eight-character lowercase hexadecimal ID and a display name. Each row in `item_slots(internal_id, slot)` assigns it to a garment slot. For example, the demo pairs `cafe4101` with `jacket`. You can assign an item to more than one slot. Every item indexed for matching needs at least one assignment. Run `uv run --locked gta-ootd lookup --help` to see the supported slots.

The wardrobe directory also holds a display review in `release.json` and its evidence file. The reference directory holds one image per pictured item, a `review.json` listing the source and image digest for each ID, and the evidence for the intended matching use. The example generator creates both tables and calculates the digests. Supply your own review and evidence for your collection. [Example generator](examples/studio.py)

Build and check each new gallery before using it. Keep reference originals, private evidence and query outputs in operator-controlled storage. The derived gallery needs its own permission before distribution. To use a different model directory, place `--models DIRECTORY` before the subcommand on each invocation. Run `uv run --locked gta-ootd --help` for all commands.
