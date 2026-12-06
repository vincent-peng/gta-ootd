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

### Update an existing wardrobe

Start in the engine checkout with the built Studio wardrobe from the jacket quickstart. The staging block takes the matching review and evidence from the verified release and checks each reference image before copying it. Use the same shell to stage a fresh directory, apply one of the two changes below, then rebuild and verify it. [Jacket quickstart](#match-a-jacket)

```sh
studio=.work/studio
stage=$(mktemp -d .work/wardrobe-update.XXXXXXXX)
wardrobe="$stage/wardrobe"
refs="$stage/references"
uv run --locked gta-ootd check "$studio/wardrobe" > "$stage/before.txt" &&
  mkdir "$wardrobe" "$refs" &&
  cp "$studio/wardrobe/catalogue.sqlite" "$studio/wardrobe/release.json" \
     "$studio/wardrobe/public-display-evidence.txt" "$wardrobe/" &&
  uv run --locked python - "$studio" "$stage" <<'PY'
import json
from pathlib import Path
import sys

from examples.studio import store_json
from gta_ootd.gallery import read_public_file

studio, stage = map(Path, sys.argv[1:])
bundle, refs = studio / "wardrobe", stage / "references"
release_id = (stage / "before.txt").read_text().split()[-1]
review = json.loads(read_public_file(bundle, "public-pip.json", release_id))["review"]
evidence_sha = review["evidence_sha256"]
evidence = read_public_file(bundle, f"public-pip-{evidence_sha}.txt", evidence_sha)
for row in review["references"]:
    name = row["file"]
    image = read_public_file(studio / "references", name, row["sha256"])
    (refs / name).write_bytes(image)
(refs / "evidence.txt").write_bytes(evidence)
store_json(refs / "review.json", review)
PY
```

**Option A. Add a jacket.** This draws a plum variation of the Studio artwork and inserts a new ID and slot. For your own item, choose an unused eight-character lowercase hexadecimal ID, enter its name, slot and source, and copy your reviewed PNG to `image` in place of the drawing step.

```sh
change=add
kit=cafe4104
source_note='Plum colourway drawn locally from the CC0 Studio jacket'
uv run --locked python - "$wardrobe/catalogue.sqlite" "$kit" "$refs/${kit}-update.png" <<'PY'
import sqlite3
import sys
from examples.studio import jacket

catalogue, kit, image = sys.argv[1:]
with sqlite3.connect(catalogue) as db:
    db.execute("INSERT INTO items(internal_id, name) VALUES (?, ?)", (kit, "Plum Studio Jacket"))
    db.execute("INSERT INTO item_slots(internal_id, slot) VALUES (?, ?)", (kit, "jacket"))
jacket("#78438c").save(image)
PY
```

**Option B. Replace a jacket image.** This keeps the ID and slot for the Teal Studio Jacket and uses the example’s alternate view as its new reference.

```sh
change=replace
kit=cafe4101
source_note='Alternate view from the CC0 Studio example, jacket-crop.png'
cp "$studio/jacket-crop.png" "$refs/${kit}-update.png"
```

**Refresh the reviews.** The builder reads the filenames listed in `review.json`. Point the item's entry at the new file and record its SHA-256. Adding an item also changes the SQLite digest in both `release.json` and `review.json`. The Studio example records your local username and today’s date. For your own inputs, identify the actual reviewer and add the applicable grant or licence to each affected evidence file before hashing it.

```sh
uv run --locked python - "$stage" "$change" "$kit" "$source_note" <<'PY'
from datetime import date
from getpass import getuser
from hashlib import sha256
import json
from pathlib import Path
import sys

from examples.studio import store_json

stage = Path(sys.argv[1])
change, kit, source = sys.argv[2:]
wardrobe, refs = stage / "wardrobe", stage / "references"
review = json.loads((refs / "review.json").read_text())
image = refs / f"{kit}-update.png"

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def record_review(document, evidence):
    with evidence.open("a", encoding="utf-8") as stream:
        stream.write(f"\n{kit}: {source}\n")
    document["evidence_sha256"] = digest(evidence)
    document["reviewed_by"] = getuser()
    document["reviewed_on"] = date.today().isoformat()

if change == "add":
    release = json.loads((wardrobe / "release.json").read_text())
    catalogue_sha = digest(wardrobe / "catalogue.sqlite")
    release["outputs"]["catalogue.sqlite"] = catalogue_sha
    display = release["public_display"]
    display["catalogue_sha256"] = catalogue_sha
    review["catalogue_sha256"] = catalogue_sha
    display["sources"].append(source)
    record_review(display, wardrobe / "public-display-evidence.txt")
    store_json(wardrobe / "release.json", release)

    reference = {"kit": kit}
    review["references"].append(reference)
elif change == "replace":
    reference = next(row for row in review["references"] if row["kit"] == kit)
else:
    raise SystemExit("Choose add or replace.")

reference.update(file=image.name, sha256=digest(image), source=source)
record_review(review, refs / "evidence.txt")
store_json(refs / "review.json", review)
PY
```

**Rebuild and verify.** The lookup should report the new release digest and rank `cafe4104` (Plum Studio Jacket) first after an addition, or `cafe4101` (Teal Studio Jacket) after an image replacement.

```sh
(
  set -eu
  uv run --locked gta-ootd build "$wardrobe" "$refs"
  uv run --locked gta-ootd check "$wardrobe" > "$stage/after.txt"
  uv run --locked gta-ootd lookup "$wardrobe" jacket "$refs/${kit}-update.png" > "$stage/lookup.json"
  uv run --locked python - "$stage" "$kit" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

stage = Path(sys.argv[1])
before = (stage / "before.txt").read_text().strip().removeprefix("Verified gallery ")
after = (stage / "after.txt").read_text().strip().removeprefix("Verified gallery ")
lookup = json.loads((stage / "lookup.json").read_text())
first = lookup["candidates"][0]
manifest_digest = sha256((stage / "wardrobe/public-pip.json").read_bytes()).hexdigest()
if before == after or not (after == manifest_digest == lookup["gallery"]):
    raise SystemExit("Unexpected gallery release")
if first["id"] != sys.argv[2]:
    raise SystemExit("Updated jacket did not rank first")
print(f"Previous gallery {before}\nUpdated gallery  {after}\nTop match        {first['id']} {first['name']}")
PY
)
```

Record the updated digest before switching consumers. On another machine, run `gta-ootd check` on the copied wardrobe and compare its digest with your record. To try the other option, start again with the staging block.

## Licences

The MIT licence covers the Pip engine, CLI, shared skill, tests, documentation and the complete `examples/studio.py` generator. Commercial use is permitted. Include the copyright and permission notice with copies or substantial portions of the software. [MIT licence](LICENSE)

Vincent Peng dedicates the original Teal, Coral and Ochre Studio Jacket designs, their three reference PNGs, `jacket-crop.png`, `empty.png`, and the `items` and `item_slots` rows for `cafe4101`, `cafe4102` and `cafe4103` to the public under CC0 1.0 Universal, to the extent of the rights he holds. You may copy these materials directly from the script or use its generated files. You may adapt them, display them, and build and share matching galleries with them, including commercially. Attribution is optional. [CC0 legal text](LICENSES/CC0-1.0.txt)

Model files and Python dependencies retain their upstream terms. Operators supply their own permissions for catalogue display, reference-image matching, screenshot processing and redistribution of galleries built from their collections. [Model sources and licences](MODELS.md)
