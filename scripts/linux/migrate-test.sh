#!/usr/bin/env bash
# Linux test-set entry point; credentials and environment setup are shared.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/migrate.sh" --test-set "$@"
