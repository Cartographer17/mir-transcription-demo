#!/usr/bin/env python3
"""Synthesize the controlled corpus. Requires FluidSynth and FluidR3_GM."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mir_demo.synthesis import build_corpus, require_fluidsynth


def main() -> None:
    print(require_fluidsynth())
    manifest = build_corpus()
    print(f"Wrote {len(manifest['examples'])} examples to data/manifest.json")
    alignment = manifest["alignment"]
    print(
        f"Alignment trim: {alignment['trim_samples']} samples "
        f"({alignment['trim_s'] * 1000:.2f} ms). Minimum measured delay "
        f"{alignment['min_delay_s'] * 1000:.2f} ms."
    )


if __name__ == "__main__":
    main()
