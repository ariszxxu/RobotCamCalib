#!/bin/zsh
set -eu
cd "${0:A:h}"
viewer_url='http://127.0.0.1:8794/'
if curl -fsS --max-time 2 "$viewer_url" >/dev/null 2>&1; then
    open "$viewer_url"
    exit 0
fi
runtime="../.venv/bin/python"
if [[ ! -x "$runtime" ]]; then
    print -u2 '请先按上级目录 README.md 创建 .venv 并安装 requirements-preview.txt。'
    exit 1
fi
(
    for attempt in {1..60}; do
        if curl -fsS --max-time 1 "$viewer_url" >/dev/null 2>&1; then
            open "$viewer_url"
            exit 0
        fi
        sleep 0.5
    done
) &
exec "$runtime" -B preview.py --port 8794
