"""Run a single simulated mono-camera GPU 30 → 50 → 30 FPS clock comparison."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from compare import HERE, ROOT, run_case, summarize


CLOCK_FIELDS = ("timestamp", "uuid", "pstate", "clocks.current.graphics",
                "clocks.current.memory", "utilization.gpu")


def read_telemetry(output):
    samples = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != len(CLOCK_FIELDS) or not row[1].startswith("GPU-"):
            continue
        sample = dict(zip(CLOCK_FIELDS, (value.strip() for value in row)))
        for key in CLOCK_FIELDS[3:]:
            value = sample[key]
            sample[key] = int(value) if value.isdecimal() else None
        samples.append(sample)
    return samples


def summarize_telemetry(samples, skip):
    steady = samples[skip:]
    return {
        "samples": len(steady),
        "pstates": dict(Counter(x["pstate"] for x in steady)),
        **{key: summarize(values) if (values := [x[key] for x in steady if x[key] is not None]) else None
           for key in CLOCK_FIELDS[3:]},
    }


def measure(args, fps, smi):
    with tempfile.TemporaryFile(mode="w+") as output, tempfile.TemporaryFile(mode="w+") as stderr:
        command = [smi, "-i", args.gpu, "--query-gpu=" + ",".join(CLOCK_FIELDS),
                   "--format=csv,noheader,nounits", "-lms", "200"]
        with subprocess.Popen(command, stdout=output, stderr=stderr, text=True) as monitor:
            try:
                result = run_case(args.engine, True, args.seconds, 30, "gpu", fps, fast=True, batch=True)
            finally:
                if monitor.poll() is None:
                    monitor.terminate()
                    try:
                        monitor.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        monitor.kill()
            output.seek(0)
            samples = read_telemetry(output.read())
            stderr.seek(0)
            diagnostic = stderr.read().strip()
    result.pop("_frame_results", None)
    result.pop("tail_profile", None)
    return {"target_fps": fps, "detection": result, "telemetry": summarize_telemetry(samples, 15),
            "telemetry_error": diagnostic, "raw_telemetry": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, help="GPU UUID from nvidia-smi -L")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/inspection_engine")
    parser.add_argument("--nvidia-smi", help="Executable path, for example /mnt/c/Windows/System32/nvidia-smi.exe")
    args = parser.parse_args()
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", args.gpu) or args.seconds < 5:
        parser.error("Use a GPU UUID and a run duration of at least 5 seconds")
    args.engine = args.engine.resolve()
    smi = args.nvidia_smi or shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    probe = json.loads(subprocess.check_output([args.engine, "opencv-info"], timeout=30, text=True))
    if not probe.get("cuda_devices"):
        raise RuntimeError(f"检测引擎看不到指定 GPU：{probe}")
    results = []
    for fps in (30, 50, 30):
        report = measure(args, fps, smi)
        results.append(report)
        print(json.dumps({key: value for key, value in report.items() if key != "raw_telemetry"}, ensure_ascii=False),
              flush=True)
    destination = HERE / f"clock-ab-{time.time_ns()}.json"
    destination.write_text(json.dumps({"gpu": args.gpu, "runs": results}, ensure_ascii=False, indent=2))
    print(f"Report: {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from None
