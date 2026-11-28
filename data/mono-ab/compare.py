"""Compare one 3200×2048 Mono8 simulation across engine revisions."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from random import Random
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


def tail_profile(frames):
    ordered = sorted(frames, key=lambda row: row["elapsed_ms"])
    size = (len(ordered) + 19) // 20
    center = (len(ordered) - size) // 2
    stages = [key for key in ordered[0]["timing_ms"] if key != "first_frame"]
    result = {}
    for name, rows in (("median_band", ordered[center:center + size]), ("slowest_5_percent", ordered[-size:])):
        result[name] = {
            "frames": len(rows),
            "elapsed_ms": summarize([row["elapsed_ms"] for row in rows]),
            "mean_stage_ms": {key: round(mean(row["timing_ms"][key] for row in rows), 3) for key in stages},
            "mean_defects": round(mean(len(row["defects"]) for row in rows), 3),
        }
    return result


def run_case(engine, profile, seconds, warmup, backend, fps, spot_kernel=None, fast=None, defects="bhd",
             profile_ccl=False, batch=None):
    env = {**os.environ, "INSPECTION_OPENCV_CUDA": "1" if backend == "gpu" else "0",
           "INSPECTION_PROFILE": "1" if profile else "0", "INSPECTION_FAST_BLACKHAT": "1" if fast else "0",
           "INSPECTION_PROFILE_CCL": "1" if profile_ccl else "0",
           "INSPECTION_BATCH_CCL": "1" if batch else "0"}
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
            "74" if batch is not None else "0", "0", "1",
            "0", "0", "0", "b" if spot_kernel is not None else defects,
            "35", "8", "24", "80", "", "0.2", "5", "1", "5", "1", "1", "1", "300",
        ]
        if fast is not None:
            command.extend(("0", "3"))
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
        if fast is not None and any(bool(row.get("fast_blackhat")) != fast for row in frames):
            raise RuntimeError(f"Engine did not confirm fast blackhat={fast}")
        if batch is not None and any(bool(row.get("batched_ccl")) != batch for row in frames):
            raise RuntimeError(f"Engine did not confirm batched CCL={batch}")
        observed = Counter(row.get("detection_backend") for row in frames)
        if observed != {backend: len(frames)}:
            reasons = Counter(row.get("cuda_fallback", "unspecified") for row in frames)
            raise RuntimeError(f"Expected {backend}, got {dict(observed)}; fallback={dict(reasons)}")
        profiled = [row.get("timing_ms") for row in frames]
        if any(bool(timing) != profile for timing in profiled):
            raise RuntimeError(f"Expected profiling={profile} from {engine}")
        if profile_ccl and any("gpu_dark_ccl_label" not in timing for timing in profiled):
            raise RuntimeError(f"Engine does not expose detailed CCL timing: {engine}")
        metrics = [row["metrics"] for row in events if row.get("event") == "metrics"]
        summary = {
            "frames": len(frames), "elapsed_ms": summarize([row["elapsed_ms"] for row in frames]),
            "last_metrics": {key: metrics[-1].get(key) for key in
                             ("received", "detected", "capture_drops", "pool_drops", "writer_drops")} if metrics else {},
        }
        if spot_kernel is not None or batch is not None:
            summary["defects"] = dict(Counter(defect["type"] for row in frames for defect in row["defects"]))
        if batch is not None:
            summary["_frame_results"] = {
                row["frame"]: (row["verdict"], [{k: v for k, v in defect.items() if k != "image"}
                                              for defect in row["defects"]])
                for row in frames
            }
        if profile:
            summary["timing_ms"] = {key: summarize([timing[key] for timing in profiled])
                                    for key in profiled[0] if key != "first_frame"}
            if fast is not None:
                summary["tail_profile"] = tail_profile(frames)
        return summary


def compare_frames(serial, batched):
    common = serial.keys() & batched.keys()
    different = sorted(frame for frame in common if serial[frame] != batched[frame])
    return {"compared_frames": len(common), "different_frames": len(different),
            "first_differences": different[:10],
            "serial_only_frames": len(serial.keys() - common),
            "batched_only_frames": len(batched.keys() - common)}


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


def verify_fast_mask(engine, timeout):
    rng = Random(2026)
    with tempfile.TemporaryDirectory(prefix="blackhat-verify-") as temp:
        fixture = Path(temp) / "edge.pgm"
        fixture.write_bytes(b"P5\n67 41\n255\n" + bytes(rng.randrange(256) for _ in range(67 * 41)))
        cases = [(image, size, contrast) for size in (7, 21)
                 for image, contrast in ((fixture, 0), (fixture, 35), (ROOT / "samples/white-tissue.png", 35))]
        command = [str(engine), "verify-blackhat", *(str(arg) for case in cases for arg in case)]
        rows = engine_check(command, timeout, "GPU 初始化和黑帽掩膜校验").splitlines()
        if len(rows) != len(cases):
            raise RuntimeError(f"收到 {len(rows)} 条掩膜校验结果，预期 {len(cases)} 条")
        for (image, size, contrast), row in zip(cases, rows):
            if json.loads(row).get("differences") != 0:
                raise RuntimeError(f"黑帽掩膜不一致：{image.name}，核 {size}×{size}")
            print(f"{size}×{size} {image.name} contrast={contrast} {row}", flush=True)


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--spot-kernels", action="store_true", help="Compare 21, 9 and 7 on black spots only")
    mode.add_argument("--fast-blackhat", action="store_true", help="Verify the new GPU masks, then compare old and new kernels")
    mode.add_argument("--batch-ccl", action="store_true", help="Compare serial and batched CCL with fast blackhat in both")
    parser.add_argument("--profile-tail", action="store_true",
                        help="With --fast-blackhat, separately profile the median band and slowest 5%% of frames")
    parser.add_argument("--profile-ccl", action="store_true",
                        help="With --fast-blackhat, profile CCL marking, summary, readback and host wait in each band")
    parser.add_argument("--defects", choices=("b", "h", "bh", "bhd"), default="bhd",
                        help="Enabled black spots (b), hairs (h) and damage (d)")
    args = parser.parse_args()
    if min(args.seconds, args.fps, args.rounds, args.startup_timeout) <= 0 or args.warmup < 0:
        parser.error("seconds, fps, rounds and startup-timeout must be positive; warmup must be nonnegative")
    gpu_compare = args.fast_blackhat or args.batch_ccl
    if gpu_compare and args.backend != "gpu":
        parser.error("--fast-blackhat and --batch-ccl require GPU")
    if (args.profile_tail or args.profile_ccl) and not gpu_compare:
        parser.error("--profile-tail and --profile-ccl require --fast-blackhat or --batch-ccl")
    if args.batch_ccl and args.defects not in ("bh", "bhd"):
        parser.error("--batch-ccl requires at least two branches: --defects bh or bhd")
    before, after = args.before.resolve(), args.after.resolve()
    if args.backend == "gpu" and not gpu_compare:
        for engine in ((after,) if args.spot_kernels else (before, after)):
            probe = json.loads(engine_check([str(engine), "opencv-info"], args.startup_timeout, "CUDA 设备探测"))
            if not probe.get("cuda_devices"):
                parser.error(f"{engine} sees no CUDA devices")
    if args.spot_kernels:
        cases = [(f"spot-{size}", after, False, size, None, None) for size in (21, 9, 7)]
    elif gpu_compare:
        verify_fast_mask(after, args.startup_timeout)
        profile = args.profile_tail or args.profile_ccl
        if args.batch_ccl:
            cases = [("serial", after, profile, None, True, False), ("batched", after, profile, None, True, True)]
        else:
            cases = [("opencv", after, profile, None, False, None), ("fast", after, profile, None, True, None)]
    else:
        cases = [("before", before, False, None, None, None), ("after-off", after, False, None, None, None),
                 ("after-on", after, True, None, None, None)]
    reports = []
    comparisons = []
    for round_index in range(args.rounds):
        order = cases if round_index % 2 == 0 else reversed(cases)
        pair = {}
        for label, engine, profile, spot_kernel, fast, batch in order:
            result = run_case(engine, profile, args.seconds, args.warmup, args.backend, args.fps,
                              spot_kernel, fast, args.defects, args.profile_ccl, batch)
            if args.batch_ccl:
                pair[label] = result.pop("_frame_results")
            report = {"round": round_index + 1, "case": label, **result}
            reports.append(report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        if pair:
            comparison = {"round": round_index + 1, **compare_frames(pair["serial"], pair["batched"])}
            comparisons.append(comparison)
            print(json.dumps({"equivalence": comparison}, ensure_ascii=False), flush=True)
    destination = HERE / f"report-{args.backend}-{time.time_ns()}.json"
    destination.write_text(json.dumps({"settings": vars(args) | {"before": str(before), "after": str(after)},
                                       "runs": reports, "equivalence": comparisons}, indent=2))
    print(f"Report: {destination}")
    if any(not row["compared_frames"] or row["different_frames"] for row in comparisons):
        raise RuntimeError("逐帧结果校验未通过，请查看报告中的 equivalence")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
