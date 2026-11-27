#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-serve}" in
  build)
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT="${MVS_ROOT:-/opt/MVS}"
    cmake --build build --parallel
    ;;
  serve)
    python=python3
    if [[ -x .venv/bin/python ]]; then
      python=.venv/bin/python
    fi
    exec "${PYTHON:-$python}" -m uvicorn api.app:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8100}" --no-access-log
    ;;
  *) echo "用法：$0 build | serve" >&2; exit 1 ;;
esac
