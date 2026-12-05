---
name: gta-ootd
description: Match a local garment crop or outfit screenshot against a built gta-ootd wardrobe. Use for ranked clothing item IDs and names from the operator's gallery.
license: MIT
---

Run `gta-ootd` from the wardrobe project, or use the executable path the operator supplies. The CLI reads models from `.work/models` in the current directory. For a different model directory, place `--models DIRECTORY` before the subcommand. Quote each path.

- **Garment crop.** Pass the built wardrobe, garment slot and crop to `lookup`. For the Studio example, run `gta-ootd lookup .work/studio/wardrobe jacket .work/studio/jacket-crop.png`. Substitute the operator's paths and slot for other inputs. Use `gta-ootd lookup --help` for supported slots. Read the ranked `candidates` from stdout.
- **Outfit screenshot.** Pass the built wardrobe, screenshot and output directory to `scan --summary-json`. For the blank Studio example, run `gta-ootd scan --summary-json .work/studio/wardrobe .work/studio/empty.png .work/blank-scan`. Substitute the requested paths. If the operator omits the output directory, create one with `mkdir -p .work` and `mktemp -d .work/scan.XXXXXXXX`. Read the wearers in `people` and each region's `slot` and ranked `candidates` in `regions`. The detailed `public-match.json` stays in the output directory.

Report the requested IDs and names in rank order as suggestions. An empty `people` list means the scan detected no wearer. An empty candidate list means that slot returned no suggestions. On a nonzero exit, report the setup or input error. Keep image pixels and full rankings on disk. Fetch models or build a wardrobe only when the operator asks for setup.
