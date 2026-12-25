#!/bin/sh
demo_root=$(cd "$(dirname "$0")" && pwd) || exit 1
if [ ! -x "$demo_root/.venv/bin/python" ]; then
    echo "The demo environment is missing. See README.md for setup instructions."
    exit 1
fi
exec "$demo_root/.venv/bin/python" "$demo_root/sam2_gui.py" "$@"
