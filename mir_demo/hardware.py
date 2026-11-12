"""Record the machine that produced a benchmark file.

These facts describe the machine that ran the script. They are not
measurements from the presenter's System76 laptop unless that laptop is
the machine running the script.
"""

from __future__ import annotations

import os
import platform
import socket
from importlib import metadata


TRACKED_PACKAGES = (
    "numpy",
    "scipy",
    "librosa",
    "scikit-learn",
    "pretty_midi",
    "mir_eval",
    "matplotlib",
    "soundfile",
    "streamlit",
    "pandas",
    "onnxruntime",
    "basic-pitch",
    "resampy",
    "setuptools",
    "mido",
)


def _memtotal_kb() -> int | None:
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def package_versions() -> dict[str, str]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def hardware_dict() -> dict:
    cpu_model = None
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.lower().startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu_model = platform.processor() or None
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "machine": platform.machine(),
        "memtotal_kb": _memtotal_kb(),
        "gpu": "none detected (nvidia-smi is not used; this record assumes CPU execution)",
        "timing_scope": (
            "Wall times in this file were measured on this machine with "
            "time.perf_counter. They are not System76 Pop!_OS laptop timings "
            "unless hostname and platform say so."
        ),
    }
