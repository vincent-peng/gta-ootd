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

To scan your own outfit, set `wardrobe` to a built wardrobe containing the pictured jacket and `photo` to a screenshot you have permission to process. Add `--summary-json` to print the suggestions while saving the detailed report to disk.

```sh
wardrobe=.work/my-wardrobe
photo=.work/outfit.jpg
uv run --locked gta-ootd scan --summary-json "$wardrobe" "$photo" .work/result
```

The summary has `schema_version` 1, the wardrobe release digest in `gallery`, and a `people` list. Each wearer has a `box` and garment `regions`. For the first jacket suggestion, find a region with `slot` equal to `jacket` and read the first `id` in its `candidates`. Each candidate has an ID and a display name. A successful blank scan returns `"people": []`.

The full report keeps up to three ranked IDs per region in `kits` and the detailed rankings for each wearer. Box coordinates range from zero to one on the EXIF-oriented image. Small details, overlapping clothes and similar colours can yield a wrong suggestion. An absent item can still have a close neighbour. Let the player choose an item or leave it unresolved.

For jackets, Pip first compares the whole garment against every eligible reference. It also compares jacket fronts for up to 64 of the closest items. A close front match can enter the three suggestions, with the whole-jacket winner first. For a faint shirt detection, Pip checks whether the full wearer and a closer torso view agree on its location.

## Use Pip in Codex or Claude Code

Start in the Pip checkout after completing **Install and check**, including the model download. The installer needs Node.js 22.20 or newer. Each run creates a new `pip-wardrobe-demo.*` directory beside the checkout, links the project to your model files and installs the same skill for both clients from your engine's GitHub commit. [Shared skill](skills/gta-ootd/SKILL.md) · [Skills CLI](https://github.com/vercel-labs/skills/blob/v1.10.1/docs/commands.md)

```sh
PIP_ENGINE_DIR="$(pwd -P)"
export PATH="$PIP_ENGINE_DIR/.venv/bin:$PATH"
PIP_SKILL_COMMIT="$(git rev-parse HEAD)"
PIP_PROJECT_DIR="$(mktemp -d ../pip-wardrobe-demo.XXXXXXXX)"
cd "$PIP_PROJECT_DIR"
git init -q
printf '.work/\n' >> .git/info/exclude
mkdir -p .work
ln -s "$PIP_ENGINE_DIR/.work/models" .work/models
npx --yes skills@1.10.1 add "vincent-peng/gta-ootd@$PIP_SKILL_COMMIT" \
  --skill gta-ootd --agent claude-code codex --yes
python "$PIP_ENGINE_DIR/examples/studio.py" .work/studio
gta-ootd build .work/studio/wardrobe .work/studio/references
```

Run `codex` or `claude` in that directory from the same shell. In Codex, paste this prompt.

```text
Use the gta-ootd skill. Look up .work/studio/jacket-crop.png in the jacket slot of .work/studio/wardrobe.
Then scan .work/studio/empty.png against the same wardrobe and save the report in .work/blank-scan.
Give me the top jacket ID and name, and the number of wearers in the scan.
```

In Claude Code, paste this block as one message. The slash command loads the shared skill.

````text
/gta-ootd
Run these two commands with the Bash tool from the wardrobe project. From the lookup JSON, report the top jacket ID and name. From the scan JSON, report the number of wearers.

```sh
gta-ootd lookup .work/studio/wardrobe jacket .work/studio/jacket-crop.png
gta-ootd scan --summary-json .work/studio/wardrobe .work/studio/empty.png .work/blank-scan
```
````

Expect `cafe4101`, **Teal Studio Jacket**, and zero wearers. The blank scan saves its full report in `.work/blank-scan/public-match.json`. For your own outfit, substitute your built wardrobe and screenshot paths.

To repeat the skill install in a new clone of your wardrobe project, commit `skills-lock.json` and run this from the project root. On each machine, put the configured engine on `PATH` and make its model files available at `.work/models`.

```sh
npx --yes skills@1.10.1 install --frozen-lockfile --agent claude-code codex
```

## Bring your own wardrobe

Use two SQLite tables in `catalogue.sqlite`. Each row in `items(internal_id, name)` gives an item an eight-character lowercase hexadecimal ID and a display name. Each row in `item_slots(internal_id, slot)` assigns it to a garment slot. For example, the demo pairs `cafe4101` with `jacket`. You can assign an item to more than one slot. Every item indexed for matching needs at least one assignment. Run `uv run --locked gta-ootd lookup --help` to see the supported slots.

The wardrobe directory also holds a display review in `release.json` and its evidence file. The reference directory holds one image per pictured item, a `review.json` listing the source and image digest for each ID, and the evidence for the intended matching use. The example generator creates both tables and calculates the digests. Supply your own review and evidence for your collection. [Example generator](examples/studio.py)

Build and check each new gallery before using it. The gallery records the digest of the matcher code, so rerun `build` with your reviewed references and then `check` after a matcher change. Keep reference originals, private evidence and query outputs in operator-controlled storage. The derived gallery needs its own permission before distribution. To use a different model directory, place `--models DIRECTORY` before the subcommand on each invocation. Run `uv run --locked gta-ootd --help` for all commands.

## Licences

The MIT licence covers the Pip engine, CLI, shared skill, tests, documentation and the complete `examples/studio.py` generator. Commercial use is permitted. Include the copyright and permission notice with copies or substantial portions of the software. [MIT licence](LICENSE)

Vincent Peng dedicates the original Teal, Coral and Ochre Studio Jacket designs, their three reference PNGs, `jacket-crop.png`, `empty.png`, and the `items` and `item_slots` rows for `cafe4101`, `cafe4102` and `cafe4103` to the public under CC0 1.0 Universal, to the extent of the rights he holds. You may copy these materials directly from the script or use its generated files. You may adapt them, display them, and build and share matching galleries with them, including commercially. Attribution is optional. [CC0 legal text](LICENSES/CC0-1.0.txt)

Model files and Python dependencies retain their upstream terms. Operators supply their own permissions for catalogue display, reference-image matching, screenshot processing and redistribution of galleries built from their collections. [Model sources and licences](MODELS.md)
