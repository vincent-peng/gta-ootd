"""Model and parser identities shared by public gallery publication and inference."""
from hashlib import file_digest
from pathlib import Path

MODA_REPO = "HopitAI/moda-fashion-vision-fp16"
MODA_REVISION = "9f3358c2257e86c35d0525e331e0ff1cc8872911"
MODA_WEIGHTS_SHA256 = "41be1d42956162309c6be661702d9d8e444412395fe32c760f3b19c0c159251d"
MODA_PREPROCESS = "neutral-grey-pad-bicubic-224-rgb-minus-one-to-one"

PUBLIC_DETECTOR_REPO = "IDEA-Research/grounding-dino-tiny"
PUBLIC_DETECTOR_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
PUBLIC_DETECTOR_WEIGHTS_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"


def public_parser_sha256():
    parser = Path(__file__).with_name("matcher.py")
    with parser.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()
