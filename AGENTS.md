# Repository Guidelines

## Project Structure

- `src/` contains the C++17 inspection engine, MVS camera integration, collector workers, and CPU/CUDA detection code. `CMakeLists.txt` defines the native build.
- `api/` contains the FastAPI backend, SQLite configuration and results, and collector control over Unix sockets. `web/index.html` contains the browser UI, styles, and JavaScript.
- `samples/` holds bundled inspection images. `docs/` contains design, verification, and profiling notes. `scripts/nsys/` contains NVIDIA Nsight Systems profiling helpers.

## Build and Run

- `python3 -m pip install -r requirements.txt` installs the Python dependencies. Use Python 3.10 or newer.
- `./ctl.sh build-cpu` builds the CPU engine. `./ctl.sh build` enables CUDA and requires a compatible CUDA Toolkit and CUDA-enabled OpenCV build. For physical Hikrobot devices, install the MVS SDK before building. CMake looks in `/opt/MVS` by default.
- `./ctl.sh start` starts the Web service in the foreground on port 8100 by default. `./ctl.sh collector-start` starts the configured collector processes. Use `./ctl.sh collector-status` to check them. Use the same `INSPECTION_DATA` path for both services and an isolated data directory for development.

## Nsight Systems

- Use the installed Nsight Systems CLI at `/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys` for profiling. The `nsys` found through `PATH` may be an older version that cannot capture CUDA data with the installed driver.
- Pass that absolute path explicitly with `--nsys /opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys` to `scripts/nsys/profile.py` or `scripts/nsys/stats.py`. Do not rely on automatic `PATH` selection for profiling.
- Before profiling, check the CLI version with `/opt/nvidia/nsight-systems-cli/2026.6.1/target-linux-x64/nsys --version`.

### After Every Code Change

Run the build automatically after completing any code change. Use `./ctl.sh build` for CUDA deployments or `./ctl.sh build-cpu` for CPU deployments. On success, restart Web with `./ctl.sh restart` and restart affected running collector groups with `./ctl.sh collector-restart <group>`. Verify both service states and report the outcome. If the build fails, report the error and leave the running services in place.

## Coding Style

Match the surrounding code. Use four-space indentation for Python and C++ and two spaces for nested JavaScript blocks. Follow existing naming patterns such as Python `snake_case`, C++ types in `PascalCase`, and JavaScript functions in `camelCase`. Keep API field names consistent across the Python, C++, and browser code.

## Verification

There is no checked-in automated test suite or coverage threshold. Run the relevant build and exercise the changed workflow with bundled samples or line-scan simulation. For camera changes, report which SDK, transport, and hardware you verified. See `docs/line-scan-test-verification.md` for physical camera and throughput checks.

## Commits and Pull Requests

Use short imperative commit subjects, following history such as “Preserve defect shapes in recipe-based injection.” In the pull request, explain the behavior change, link related issues when available, and list verification steps and results. Include screenshots for visible UI changes. Keep local databases, evidence images, SDK logs, and build output out of commits.
