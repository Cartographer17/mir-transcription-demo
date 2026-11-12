"""The reviewed baseline metric files must stay byte-identical."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BASELINE_CSV = "c5c20eaa938d6fa84ad579e5a008f99c07ee236dd3c81e0af4252d7ec8738d44"
BASELINE_JSON = "14ec5eb43468770aefe083553961df8a174ce9cac7feeda093dcfe6c0b1cbef1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_reviewed_baseline_hashes():
    assert _sha256(ROOT / "outputs" / "metrics" / "results.csv") == BASELINE_CSV
    assert _sha256(ROOT / "outputs" / "metrics" / "results.json") == BASELINE_JSON
