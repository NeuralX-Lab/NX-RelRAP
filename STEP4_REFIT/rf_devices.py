"""Select up to two physical GPUs and respect the available Linux CPU set."""
import os
import shutil
import subprocess


def devices():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    available = {}
    for line in output.splitlines():
        index, uuid = map(str.strip, line.split(",", 1))
        if not uuid.startswith("GPU-") or uuid in available.values():
            raise RuntimeError(f"Invalid GPU entry: {line}")
        available[int(index)] = uuid
    requested = os.environ.get("RF_GPUS", "").strip()
    if requested:
        ids = [int(x) for x in requested.split(",")]
    else:
        ids = sorted(available)[:2]
    if not 1 <= len(ids) <= 2 or len(set(ids)) != len(ids) or not set(ids) <= available.keys():
        raise ValueError(f"RF_GPUS={requested!r}: choose one or two of {sorted(available)}")
    print("GPU slots mapped to physical devices", ids, flush=True)
    return [available[i] for i in ids]


def affinity(slot):
    # Prefer balanced 8-core CPU ranges when >=24 logical cores are available.
    cpus = os.getenv(f"RF_CPUS{slot}")
    if cpus is None and hasattr(os, "sched_getaffinity"):
        if set(range(8,24)).issubset(os.sched_getaffinity(0)):
            cpus = ("8-15", "16-23")[slot]
    if cpus and shutil.which("taskset"):
        return ["taskset", "-c", cpus]
    return []
