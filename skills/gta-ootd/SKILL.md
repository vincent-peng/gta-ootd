---
name: gta-ootd
description: Match a local garment crop or outfit screenshot against a built gta-ootd wardrobe. Use for ranked clothing item IDs and names from the operator's gallery.
license: MIT
---

Run the configured local matcher from the wardrobe project. If `PIP_ENGINE_DIR` is set, use `"$PIP_ENGINE_DIR/.venv/bin/gta-ootd"`. Otherwise use the operator's installed `gta-ootd` executable. Pass a supplied model directory or `"$PIP_MODELS"` as `--models DIRECTORY` **before** the subcommand. Without this option the CLI looks in `.work/models` in the current directory. Quote each path.

- **Garment crop.** Run `gta-ootd lookup WARDROBE SLOT IMAGE` with the garment's slot. Use `gta-ootd lookup --help` for supported slots. Read the ranked `candidates` from stdout.
- **Outfit screenshot.** Run `gta-ootd scan --summary-json WARDROBE IMAGE OUTPUT`. Use the requested output directory or create a fresh one with `mkdir -p .work` and `mktemp -d .work/scan.XXXXXXXX`. Read stdout. Each wearer in `people` has garment `regions` with a `slot` and ranked `candidates`. The detailed report stays in `OUTPUT/public-match.json`.

Report the requested IDs and names in rank order as suggestions. An empty `people` list means the scan detected no wearer. An empty candidate list means that slot returned no suggestions. On a nonzero exit, report the setup or input error. Keep image pixels and full rankings on disk. Fetch models or build a wardrobe only when the operator asks for setup.
