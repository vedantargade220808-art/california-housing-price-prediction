#!/bin/sh
set -eu

launcher=$(realpath -- "$0")
web_dir=$(dirname -- "$launcher")
project_dir=$(dirname -- "$web_dir")
python="$project_dir/.venv/bin/python"

if [ ! -x "$python" ]; then
    printf 'The project Python environment is missing. See %s/README.md for setup.\n' "$project_dir" >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
exec "$python" "$web_dir/server.py" --port 0 --open
