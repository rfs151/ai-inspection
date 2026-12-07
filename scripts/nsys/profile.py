#!/usr/bin/env python3
"""Profile one or two MVS cameras in a collector group with Nsight Systems."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NSYS = "/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys"
OPENER = build_opener(ProxyHandler({}))


def request(api, path, method="GET", body=None):
    data = None if body is None else json.dumps(body).encode()
    req = Request(api.rstrip("/") + path, data=data, method=method,
                  headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with OPENER.open(req, timeout=15) as response:
            return json.load(response)
    except HTTPError as error:
        try:
            detail = json.load(error).get("detail", str(error))
        except (ValueError, OSError):
            detail = str(error)
        raise RuntimeError(f"API {method} {path}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"无法访问 Web API {api}: {error}") from error


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, choices=(1, 2), required=True,
                        help="本次采样启动的相机数量")
    parser.add_argument("--group", type=int, required=True, help="当前布局中的采集组号")
    parser.add_argument("--camera-id", action="append", default=[],
                        help="相机 ID，可重复指定；不指定时按相机编号选择")
    parser.add_argument("--seconds", type=int, default=90, help="Nsight 采样时长，默认 90 秒")
    parser.add_argument("--api", default=os.getenv("INSPECTION_API", "http://127.0.0.1:8100"))
    parser.add_argument("--nsys", default=os.getenv("NSYS_BIN") or shutil.which("nsys") or DEFAULT_NSYS)
    parser.add_argument("--output-root", type=Path, default=Path("/tmp/inspection-nsys"))
    parser.add_argument("--dry-run", action="store_true", help="只检查配置并打印命令，不重启服务或启动相机")
    args = parser.parse_args()
    if args.seconds < 15:
        parser.error("--seconds 至少为 15")
    if args.camera_id and len(args.camera_id) != args.cameras:
        parser.error("--camera-id 的数量必须与 --cameras 相同")
    if len(set(args.camera_id)) != len(args.camera_id):
        parser.error("--camera-id 不能重复")
    return args


def shell_wrapper(path, nsys, engine, report_prefix, seconds):
    command = [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
               f"--duration={seconds}", "--kill=none", "--force-overwrite=true",
               "-o", str(report_prefix), str(engine), '"$@"']
    separator = " \\\n  "
    rendered = separator.join(shlex.quote(item) if item != '"$@"' else item for item in command)
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\nexec " + rendered + "\n")
    path.chmod(0o755)


def main():
    args = parse_args()
    nsys = shutil.which(args.nsys) if "/" not in args.nsys else args.nsys
    if not nsys or not Path(nsys).is_file():
        raise RuntimeError(f"找不到 Nsight Systems CLI：{args.nsys}；请用 --nsys 指定可执行文件")
    if not os.access(nsys, os.X_OK):
        raise RuntimeError(f"Nsight Systems CLI 不可执行：{nsys}")
    engine = Path(os.getenv("INSPECTION_ENGINE", ROOT / "build/inspection_engine")).resolve()
    ctl = ROOT / "ctl.sh"
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise RuntimeError(f"检测引擎不存在或不可执行：{engine}；先运行 ./ctl.sh build-gpu")

    state = request(args.api, "/api/camera-run?map_length_m=30")
    group_info = next((item for item in state["collector_groups"] if item["group"] == args.group), None)
    if not group_info:
        raise RuntimeError(f"采集组 {args.group} 不在当前布局中")
    if group_info.get("detection_backend") != "gpu":
        raise RuntimeError(f"采集组 {args.group} 当前不是 GPU 检测模式")
    settings_reply = request(args.api, f"/api/collector-settings?group={args.group}")
    settings = settings_reply.get("settings") or {}
    gpu_profile = settings.get("gpu") or {}
    if not gpu_profile.get("profile"):
        print("提示：GPU 逐帧 profiling 未开启；Nsight 时间线仍会采集 CUDA kernel/API。", file=sys.stderr)
    if not gpu_profile.get("profile_ccl"):
        print("提示：连通域细分计时未开启；应用层 CCL 子阶段统计不会出现在结果中。", file=sys.stderr)

    layout_id = state.get("layout", {}).get("id") if state.get("layout") else ""
    group_cameras = [camera for camera in state["cameras"]
                     if (camera.get("capture_group") or 1) == args.group and camera.get("enabled")]
    if args.camera_id:
        by_id = {camera["id"]: camera for camera in group_cameras}
        missing = [camera_id for camera_id in args.camera_id if camera_id not in by_id]
        if missing:
            raise RuntimeError("指定相机未启用或不属于该采集组：" + ", ".join(missing))
        selected = [by_id[camera_id] for camera_id in args.camera_id]
    else:
        selected = sorted(group_cameras, key=lambda camera: camera["camera_number"])[:args.cameras]
    if len(selected) != args.cameras:
        raise RuntimeError(f"采集组 {args.group} 只有 {len(group_cameras)} 台已启用相机，无法采集 {args.cameras} 路")
    active_group_cameras = [camera for camera in group_cameras if camera.get("state") != "stopped"]
    if active_group_cameras:
        names = "、".join(camera["name"] for camera in active_group_cameras)
        raise RuntimeError(f"请先在采集检测页面停止采集组 {args.group} 的相机：{names}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    profile_dir = args.output_root.resolve() / f"group{args.group}-{args.cameras}cam-{stamp}"
    profile_dir.mkdir(parents=True, exist_ok=False)
    report_prefix = profile_dir / f"group{args.group}-{args.cameras}cam"
    wrapper = profile_dir / "inspection-engine-nsys"
    shell_wrapper(wrapper, nsys, engine, report_prefix, args.seconds)
    selected_text = ", ".join(f"{camera['camera_number']}:{camera['name']}[{camera['id']}]" for camera in selected)
    print(f"采集组：{args.group}；相机：{selected_text}")
    print(f"Nsight 报告：{report_prefix}.nsys-rep")
    print(f"Wrapper：{wrapper}")
    print(f"重启命令：INSPECTION_ENGINE={shlex.quote(str(wrapper))} {shlex.quote(str(ctl))} collector-restart {args.group}")
    if args.dry_run:
        print("dry-run：未重启采集组，未启动相机。")
        return 0

    environment = os.environ.copy()
    environment["INSPECTION_ENGINE"] = str(wrapper)
    started = []
    try:
        subprocess.run([str(ctl), "collector-restart", str(args.group)], cwd=ROOT,
                       env=environment, check=True)
        for camera in selected:
            query = "?" + urlencode({"layout_id": layout_id}) if layout_id else ""
            request(args.api, f"/api/cameras/{camera['id']}/start{query}", method="POST")
            started.append(camera)
            print(f"已启动相机 {camera['camera_number']} · {camera['name']}")
        # The Nsight duration starts with the collector wrapper, slightly before API camera start.
        deadline = time.monotonic() + args.seconds + 3
        while time.monotonic() < deadline:
            time.sleep(min(1, deadline - time.monotonic()))
        print("Nsight 时间窗口已结束，正在停止本次启动的相机…")
    finally:
        for camera in started:
            try:
                query = "?" + urlencode({"layout_id": layout_id}) if layout_id else ""
                request(args.api, f"/api/cameras/{camera['id']}/stop{query}", method="POST")
            except RuntimeError as error:
                print(f"停止相机 {camera['camera_number']} 失败：{error}", file=sys.stderr)

    report = Path(str(report_prefix) + ".nsys-rep")
    if not report.is_file():
        raise RuntimeError(f"Nsight 报告未生成：{report}；请检查采集组日志和 Nsight 版本")
    stats_script = Path(__file__).with_name("stats.py")
    subprocess.run([sys.executable, str(stats_script), str(report), "--nsys", nsys], cwd=ROOT, check=True)
    print(f"完成。采集组保持运行、相机已停止；报告目录：{profile_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"错误：{error}", file=sys.stderr)
        raise SystemExit(2)
