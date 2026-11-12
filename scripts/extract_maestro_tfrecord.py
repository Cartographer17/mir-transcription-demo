#!/usr/bin/env python3
"""Pull one MAESTRO v3 example out of the public test TFRecords.

Does not download the 108 GB zip. Streams each test shard, keeps the example
whose id contains the requested audio filename, and writes that example's
audio bytes. Other shards are not stored.
"""

from __future__ import annotations

import struct
import sys
import urllib.request
from pathlib import Path

import tensorflow as tf

BUCKET = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0"
N_SHARDS = 25


def _read_exact(stream, count: int) -> bytes:
    chunks = []
    remaining = count
    while remaining:
        block = stream.read(remaining)
        if not block:
            raise EOFError(f"short read, wanted {count}")
        chunks.append(block)
        remaining -= len(block)
    return b"".join(chunks)


def extract(wanted: dict[str, Path]) -> None:
    """``wanted`` maps an audio filename to the wav path to write."""
    remaining = {name.encode(): path for name, path in wanted.items()}
    for shard in range(N_SHARDS):
        if not remaining:
            return
        name = f"maestro-v3.0.0_ns_wav_test.tfrecord-{shard:05d}-of-{N_SHARDS:05d}"
        url = f"{BUCKET}/{name}"
        print("scanning", name, "still", len(remaining), flush=True)
        with urllib.request.urlopen(url) as stream:
            index = 0
            while True:
                header = stream.read(8)
                if not header:
                    break
                if len(header) < 8:
                    raise EOFError("truncated length")
                length = struct.unpack("<Q", header)[0]
                _read_exact(stream, 4)
                payload = _read_exact(stream, length)
                _read_exact(stream, 4)
                index += 1
                hit = next((needle for needle in remaining if needle in payload), None)
                if hit is None:
                    continue
                example = tf.train.Example()
                example.ParseFromString(payload)
                audio = example.features.feature["audio"].bytes_list.value[0]
                example_id = example.features.feature["id"].bytes_list.value[0].decode()
                destination = remaining.pop(hit)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(audio)
                print("FOUND", name, "record", index, example_id, "bytes", len(audio), flush=True)
                if not remaining:
                    return
    raise SystemExit("not found: " + ", ".join(needle.decode() for needle in remaining))


if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) % 2 == 0:
        raise SystemExit("usage: extract_maestro_tfrecord.py AUDIO_FILENAME DEST.wav [AUDIO_FILENAME DEST.wav ...]")
    pairs = {}
    args = sys.argv[1:]
    for index in range(0, len(args), 2):
        pairs[args[index]] = Path(args[index + 1])
    extract(pairs)
