"""Compare one 3200×2048 Mono8 simulation across engine revisions."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def summarize(values):
    ordered = sorted(values)
    return dict(
        mean=round(mean(values), 3),
        median=round(median(values), 3),
        p95=round(ordered[(95 * len(ordered) + 99) // 100 - 1], 3),
    )


def run_case(engine, profile, seconds, warmup, backend, fps, spot_kernel=None):
    env = {**os.environ, "INSPECTION_OPENCV_CUDA": "1" if backend == "gpu" else "0",
           "INSPECTION_PROFILE": "1" if profile else "0"}
    if spot_kernel is not None:
        env["INSPECTION_SPOT_KERNEL"] = str(spot_kernel)
    with tempfile.TemporaryDirectory(prefix="mono-ab-") as temp:
        directory = Path(temp)
        output = directory / "results.jsonl"
        errors = directory / "engine.log"
        epoch = time.monotonic_ns() // 1_000_000 + 2000
        command = [
            str(engine), "virtual-area", str(directory), str(ROOT / "samples/white-tissue.png"),
            "3200", "2048", str(fps), "2500", str(epoch), "151", "96.256",
            "0", "0", "1",
            "0", "0", "0", "b" if spot_kernel is not None else "bhd",
            "35", "8", "24", "80", "", "0.2", "5", "1", "5", "1", "1", "1", "300",
        ]
        with output.open("wb") as stdout, errors.open("wb") as stderr:
            with subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                  stdout=stdout, stderr=stderr) as process:
                try:
                    process.wait(timeout=seconds + 2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                        raise RuntimeError(f"Engine did not stop: {engine}")
        if process.returncode:
            raise RuntimeError(f"{engine} exited {process.returncode}: {errors.read_text()[-1500:]}")
        events = [json.loads(line) for line in output.read_text().splitlines()]
        frames = [row for row in events if row.get("frame", 0) > warmup and "elapsed_ms" in row]
        if not frames:
            raise RuntimeError(f"No steady-state frames from {engine}: {errors.read_text()[-1500:]}")
        if spot_kernel is not None and any(row.get("spot_kernel_size") != spot_kernel for row in frames):
            raise RuntimeError(f"Engine did not confirm the requested {spot_kernel}×{spot_kernel} kernel")
        observed = Counter(row.get("detection_backend") for row in frames)
        if observed != {backend: len(frames)}:
            reasons = Counter(row.get("cuda_fallback", "unspecified") for row in frames)
            raise RuntimeError(f"Expected {backend}, got {dict(observed)}; fallback={dict(reasons)}")
        profiled = [row.get("timing_ms") for row in frames]
        if any(bool(timing) != profile for timing in profiled):
            raise RuntimeError(f"Expected profiling={profile} from {engine}")
        metrics = [row["metrics"] for row in events if row.get("event") == "metrics"]
        summary = {
            "frames": len(frames), "elapsed_ms": summarize([row["elapsed_ms"] for row in frames]),
            "last_metrics": {key: metrics[-1].get(key) for key in
                             ("received", "detected", "capture_drops", "pool_drops", "writer_drops")} if metrics else {},
        }
        if spot_kernel is not None:
            summary["defects"] = dict(Counter(defect["type"] for row in frames for defect in row["defects"]))
        if profile:
            summary["timing_ms"] = {key: summarize([timing[key] for timing in profiled])
                                    for key in profiled[0] if key != "first_frame"}
        return summary


def engine_check(command, timeout, description):
    for attempt in range(2):
        print(f"{description}（第 {attempt + 1} 次，最多等待 {timeout:g} 秒）…", flush=True)
        try:
            return subprocess.run(command, capture_output=True, check=True, text=True, timeout=timeout,
                                  env={**os.environ, "INSPECTION_OPENCV_CUDA": "1"}).stdout
        except subprocess.TimeoutExpired as error:
            partial = error.stdout or b""
            if isinstance(partial, bytes):
                partial = partial.decode(errors="replace")
            if attempt:
                detail = f"\n已输出：{partial[-1000:]}" if partial else ""
                raise RuntimeError(f"{description}连续两次超时。请在同一 WSL 终端检查 /usr/lib/wsl/lib/nvidia-smi -L。{detail}") from None
        except subprocess.CalledProcessError as error:
            detail = "\n".join(part.strip() for part in (error.stdout, error.stderr) if part and part.strip())
            raise RuntimeError(f"{description}失败（退出码 {error.returncode}）\n{detail[-2000:]}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=HERE / "before-build/inspection_engine")
    parser.add_argument("--after", type=Path, default=ROOT / "build/inspection_engine")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--fps", type=float, default=20)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--startup-timeout", type=float, default=45,
                        help="Timeout in seconds for each GPU startup or mask verification attempt")
    parser.add_argument("--spot-kernels", action="store_true", help="Compare 21, 9 and 7 on black spots only")
    args = parser.parse_args()
    if min(args.seconds, args.fps, args.rounds, args.startup_timeout) <= 0 or args.warmup < 0:
        parser.error("seconds, fps, rounds and startup-timeout must be positive; warmup must be nonnegative")
    before, after = args.before.resolve(), args.after.resolve()
    if args.backend == "gpu":
        for engine in ((after,) if args.spot_kernels else (before, after)):
            probe = json.loads(engine_check([str(engine), "opencv-info"], args.startup_timeout, "CUDA 设备探测"))
            if not probe.get("cuda_devices"):
                parser.error(f"{engine} sees no CUDA devices")
    if args.spot_kernels:
        cases = [(f"spot-{size}", after, False, size) for size in (21, 9, 7)]
    else:
        cases = [("before", before, False, None), ("after-off", after, False, None),
                 ("after-on", after, True, None)]
    reports = []
    for round_index in range(args.rounds):
        order = cases if round_index % 2 == 0 else reversed(cases)
        for label, engine, profile, spot_kernel in order:
            result = run_case(engine, profile, args.seconds, args.warmup, args.backend, args.fps,
                              spot_kernel)
            report = {"round": round_index + 1, "case": label, **result}
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
    destination = HERE / f"report-{args.backend}-{time.time_ns()}.json"
    destination.write_text(json.dumps({"settings": vars(args) | {"before": str(before), "after": str(after)},
                                       "runs": reports}, indent=2))
    print(f"Report: {destination}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
