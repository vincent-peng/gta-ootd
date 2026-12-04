# Model sources

Pip downloads model files only when you run `fetch-models`. It checks the downloaded files against the digests in the package. Both models run on your machine.

| Use | Upstream checkpoint | Revision | Weight SHA-256 | Publisher’s licence |
| --- | --- | --- | --- | --- |
| Person and garment boxes | IDEA-Research Grounding DINO Tiny | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` | Apache-2.0. [Checkpoint card](https://huggingface.co/IDEA-Research/grounding-dino-tiny/blob/a2bb814dd30d776dcf7e30523b00659f4f141c71/README.md) |
| Clothing image embeddings | HopitAI MODA Fashion Vision FP16 | `9f3358c2257e86c35d0525e331e0ff1cc8872911` | `41be1d42956162309c6be661702d9d8e444412395fe32c760f3b19c0c159251d` | MIT. [Checkpoint card](https://huggingface.co/HopitAI/moda-fashion-vision-fp16/blob/9f3358c2257e86c35d0525e331e0ff1cc8872911/README.md) |

The pinned Python dependencies are in `uv.lock`. When redistributing third-party files, retain the notices and licence terms applicable to those files. A wardrobe operator supplies separate permission for their item records, images and uses of the resulting gallery.
