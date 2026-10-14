#!/usr/bin/env bash
# Use Bash explicitly: bash scripts/linux/migrate.sh run --config transfer.local.json
set -euo pipefail

test_set=false
transfer_module=anyhand_toolkit.transfer
if [[ "${1:-}" == --test-set ]]; then
    test_set=true
    transfer_module=anyhand_toolkit.test_transfer
    shift
fi

usage() {
    if [[ "$test_set" == true ]]; then
        cat <<'USAGE'
Usage: bash scripts/linux/migrate-test.sh ACTION [--config PATH] [OPTIONS]

Actions: discover, run, status, retry-quarantine, prepare-readme, publish-readme
For run: --max-bundles 1 tests the first source TAR; --no-progress disables bars.
Without --config, creates/uses transfer.test.linux.local.json from the Linux example.
Uses active Conda/venv, or creates .venv-transfer with Python 3.10+.
ANYHAND_PYTHON can select an interpreter explicitly.
Draft Dataverse credentials and HF authentication are prompted locally.
Temporary payloads are removed; README changes use separate explicit actions.
USAGE
        return
    fi
    cat <<'USAGE'
Usage: bash scripts/linux/migrate.sh ACTION --config PATH [OPTIONS]

Actions: discover, prepare-card, fill, run, status, publish-card, retry-quarantine, repair-layout, reset-smoke
For fill/run: --max-bundles 1 tests the first big TAR; --no-progress disables bars.
For repair-layout: --dry-run writes the local path-change plan without HF writes.
For reset-smoke: --max-bundles 1 resets the first bundle; --delete-hf-files also removes its verified HF files.
Uses active Conda/venv, or creates .venv-transfer with python3 (Python 3.10+).
ANYHAND_PYTHON can select an interpreter explicitly.
Missing draft Dataverse credentials and HF login are prompted locally.
USAGE
}

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ $# -eq 0 ]]; then usage; exit 2; fi
for arg in "$@"; do
    if [[ "$arg" == '-h' || "$arg" == '--help' ]]; then usage; exit 0; fi
done
action=$1
if [[ "$test_set" == true ]]; then
    case "$action" in
        discover|run|status|retry-quarantine|prepare-readme|publish-readme) ;;
        *) usage; exit 2 ;;
    esac
else
    case "$action" in
        discover|prepare-card|fill|run|status|publish-card|retry-quarantine|repair-layout|reset-smoke) ;;
        *) usage; exit 2 ;;
    esac
fi
cli_args=("$@")
dry_run=false
delete_hf_files=false
for arg in "$@"; do
    if [[ "$arg" == '--dry-run' ]]; then dry_run=true; fi
    if [[ "$arg" == '--delete-hf-files' ]]; then delete_hf_files=true; fi
done
config=''
for ((i=1; i<${#cli_args[@]}; i++)); do
    case "${cli_args[$i]}" in
        --config)
            if ((i+1 >= ${#cli_args[@]})); then fail '--config needs a path'; fi
            config=${cli_args[$((i+1))]}
            ;;
        --config=*) config=${cli_args[$i]#--config=} ;;
    esac
done
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
toolkit_root=$(cd -- "$script_dir/../.." && pwd)
if [[ "$test_set" == true && -z "$config" ]]; then
    config="$toolkit_root/transfer.test.linux.local.json"
    if [[ ! -f "$config" ]]; then
        cp -- "$toolkit_root/transfer.test.linux.example.json" "$config"
    fi
    cli_args+=(--config "$config")
fi
[[ -n "$config" && -f "$config" ]] || fail 'Pass --config with an existing local JSON file.'
if [[ -n "${ANYHAND_PYTHON:-}" ]]; then
    python_bin=$ANYHAND_PYTHON
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
    python_bin="$CONDA_PREFIX/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    python_bin="$VIRTUAL_ENV/bin/python"
else
    python_bin="$toolkit_root/.venv-transfer/bin/python"
    if [[ ! -x "$python_bin" ]]; then
        bootstrap_python=$(command -v python3 || command -v python || true)
        [[ -n "$bootstrap_python" ]] || fail 'Install Python 3.10+ or activate a Conda environment.'
        "$bootstrap_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || fail 'Python 3.10+ is required.'
        "$bootstrap_python" -m venv "$toolkit_root/.venv-transfer" || fail 'venv setup failed. Install python3-venv or use Conda.'
    fi
fi
"$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || fail 'Select a working Python 3.10+ interpreter.'
printf 'Using Python: %s\n' "$python_bin"
if ! "$python_bin" -c "import $transfer_module, requests, huggingface_hub, tqdm" 2>/dev/null; then
    "$python_bin" -m pip install -e "$toolkit_root[transfer]"
fi

if [[ "$action" == discover || "$action" == fill || "$action" == run ]]; then
    is_draft=$("$python_bin" -c 'import json, sys; print(int(json.load(open(sys.argv[1], encoding="utf-8")).get("version") == ":draft"))' "$config")
    if [[ "$is_draft" == 1 && -z "${DATAVERSE_TOKEN:-}" ]]; then
        [[ -t 0 ]] || fail 'Draft source needs DATAVERSE_TOKEN. Run interactively in tmux for a hidden prompt.'
        set +x
        IFS= read -r -s -p 'Dataverse API token (hidden; not preview-link token): ' DATAVERSE_TOKEN
        printf '\n' >&2
        [[ -n "$DATAVERSE_TOKEN" ]] || fail 'Dataverse API token cannot be empty.'
        export DATAVERSE_TOKEN
    fi
fi
if [[ "$dry_run" == false && ( "$action" == run || "$action" == publish-card || "$action" == repair-layout || "$action" == prepare-readme || "$action" == publish-readme || ( "$action" == reset-smoke && "$delete_hf_files" == true ) ) ]]; then
    if ! "$python_bin" -c 'from huggingface_hub import get_token; import sys; sys.exit(0 if get_token() else 1)'; then
        [[ -t 0 ]] || fail 'Authenticate interactively with hf auth login, or supply HF_TOKEN locally.'
        printf 'Authenticate with an HF token that can write to your dataset.\n'
        "$python_bin" -m huggingface_hub.cli.hf auth login
    fi
fi

# Credentials entered here belong to this invocation, not the caller's shell.
# All CLI arguments and its exit code are preserved.
exec "$python_bin" -u -m "$transfer_module" "${cli_args[@]}"
