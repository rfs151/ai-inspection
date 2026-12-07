#!/usr/bin/env python3
"""Export Nsight Systems summaries and calculate CUDA stream overlap."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


DEFAULT_NSYS = "/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys"


def quantile(values, fraction):
    if not values:
        return 0.0
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def stream_overlap(intervals):
    events = []
    for start, end, stream in intervals:
        events.append((start, 1, stream))
        events.append((end, -1, stream))
    events.sort(key=lambda event: (event[0], event[1]))  # end events before starts at equal timestamps
    active = {}
    previous = None
    overlap = 0
    for timestamp, direction, stream in events:
        if previous is not None and len(active) >= 2:
            overlap += timestamp - previous
        if direction < 0:
            active[stream] -= 1
            if active[stream] == 0:
                del active[stream]
        else:
            active[stream] = active.get(stream, 0) + 1
        previous = timestamp
    return overlap


def union_time(intervals):
    if not intervals:
        return 0
    merged = []
    for start, end, _ in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return sum(end - start for start, end in merged)


def parse_trace(path):
    kernels = []
    copies = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.DictReader(source)
        for row in rows:
            try:
                start = int(row["Start (ns)"])
                duration = int(row["Duration (ns)"])
            except (KeyError, TypeError, ValueError):
                continue
            name = (row.get("Name") or "").strip()
            if not name or duration <= 0:
                continue
            if (row.get("GrdX") or "").strip():
                device = row.get("Device", "")
                context = row.get("Ctx", "")
                stream = row.get("Strm", "")
                key = f"{device}/ctx{context}/stream{stream}"
                kernels.append({"start": start, "end": start + duration, "duration": duration,
                                "stream": key, "name": name})
            elif "memcpy" in name.lower() or "memset" in name.lower():
                copies.append({"name": name, "duration_ns": duration,
                               "bytes": row.get("Bytes (MB)", "")})
    return kernels, copies


def parse_sync_calls(path):
    counts = {}
    durations = {}
    if not path.is_file():
        return counts, durations
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            name = (row.get("Name") or "").strip()
            if "Synchronize" not in name:
                continue
            try:
                duration = int(row.get("Duration (ns)") or 0)
            except ValueError:
                duration = 0
            counts[name] = counts.get(name, 0) + 1
            durations[name] = durations.get(name, 0) + duration
    return counts, durations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Nsight .nsys-rep file")
    parser.add_argument("--nsys", default=shutil.which("nsys") or DEFAULT_NSYS)
    parser.add_argument("--output-dir", type=Path, help="统计文件目录，默认与报告同目录")
    args = parser.parse_args()
    report = args.report.resolve()
    nsys = shutil.which(args.nsys) if "/" not in args.nsys else args.nsys
    if not report.is_file():
        parser.error(f"报告不存在：{report}")
    if not nsys or not Path(nsys).is_file():
        parser.error(f"找不到 Nsight Systems CLI：{args.nsys}")

    output_dir = (args.output_dir or report.parent / "stats").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / report.stem
    subprocess.run([nsys, "stats", "--force-export=true", f"--output={prefix}", "--format=csv",
                    "--report=cuda_gpu_trace,cuda_gpu_kern_sum,cuda_api_sum,cuda_api_trace,cuda_gpu_mem_time_sum",
                    str(report)], check=True)
    trace_path = Path(str(prefix) + "_cuda_gpu_trace.csv")
    if not trace_path.is_file() or trace_path.stat().st_size == 0:
        raise RuntimeError("Nsight 没有导出 CUDA GPU trace；确认采样包含 CUDA kernel，并使用支持当前 CUDA 驱动的 Nsight 版本")

    kernels, copies = parse_trace(trace_path)
    sync_counts, sync_durations = parse_sync_calls(Path(str(prefix) + "_cuda_api_trace.csv"))
    intervals = [(item["start"], item["end"], item["stream"]) for item in kernels]
    per_stream = {}
    name_totals = {}
    for item in kernels:
        bucket = per_stream.setdefault(item["stream"], {"kernels": 0, "busy_ns": 0})
        bucket["kernels"] += 1
        bucket["busy_ns"] += item["duration"]
        name_totals[item["name"]] = name_totals.get(item["name"], 0) + item["duration"]
    durations = [item["duration"] for item in kernels]
    summary = {
        "report": str(report),
        "kernel_count": len(kernels),
        "stream_count": len(per_stream),
        "gpu_kernel_union_ms": union_time(intervals) / 1e6,
        "kernel_busy_sum_ms": sum(durations) / 1e6,
        "cross_stream_overlap_ms": stream_overlap(intervals) / 1e6,
        "kernel_duration_ms": {"median": statistics.median(durations) / 1e6 if durations else 0,
                               "p95": quantile(durations, .95) / 1e6,
                               "p99": quantile(durations, .99) / 1e6},
        "streams": {key: {"kernels": value["kernels"], "busy_sum_ms": value["busy_ns"] / 1e6}
                    for key, value in sorted(per_stream.items())},
        "top_kernels": [{"name": name, "busy_sum_ms": total / 1e6}
                        for name, total in sorted(name_totals.items(), key=lambda item: item[1], reverse=True)[:20]],
        "memcpy_memset_event_count": len(copies),
        "synchronization_api_calls": sync_counts,
        "synchronization_api_time_ms": {name: duration / 1e6 for name, duration in sync_durations.items()},
        "csv_files": [str(path) for path in sorted(output_dir.glob(report.stem + "_*.csv"))],
    }
    summary_path = output_dir / f"{report.stem}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"报告：{report}")
    print(f"CUDA kernels：{summary['kernel_count']}；streams：{summary['stream_count']}")
    print(f"GPU kernel union：{summary['gpu_kernel_union_ms']:.3f} ms；跨流重叠：{summary['cross_stream_overlap_ms']:.3f} ms")
    print(f"Kernel 时长 median/P95/P99：{summary['kernel_duration_ms']['median']:.4f} / "
          f"{summary['kernel_duration_ms']['p95']:.4f} / {summary['kernel_duration_ms']['p99']:.4f} ms")
    for stream, values in summary["streams"].items():
        print(f"  {stream}: {values['kernels']} kernels，busy sum {values['busy_sum_ms']:.3f} ms")
    if sync_counts:
        print("Synchronization API calls：" + "，".join(f"{name} {count} 次 / {sync_durations[name] / 1e6:.3f} ms"
                                                             for name, count in sorted(sync_counts.items())))
    print(f"统计 JSON：{summary_path}")
    print(f"Nsight CSV：{output_dir / (report.stem + '_cuda_gpu_trace.csv')} 等")
    print("注意：kernel busy sum 是事件耗时总和，存在并行时可能大于 GPU union；两者都不是应用检测 P95/P99。")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"错误：{error}", file=sys.stderr)
        raise SystemExit(2)
