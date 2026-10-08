"""Exercise Bash argument/credential handling without network calls."""

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux Bash launcher")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "linux" / "migrate.sh"


def invoke(tmp_path, args, *, draft=False, token=None, exit_code=0):
    config = tmp_path / "config with spaces.json"
    config.write_text(json.dumps({"version": ":draft" if draft else "1.0"}))
    capture = tmp_path / "calls.jsonl"
    interpreter = tmp_path / "fake python"
    interpreter.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
if '-c' in sys.argv:
    code = sys.argv[sys.argv.index('-c') + 1]
    if 'json.load' in code:
        print(int(json.load(open(sys.argv[-1])).get('version') == ':draft'))
    sys.exit(0)
with open(os.environ['TEST_CAPTURE'], 'a') as stream:
    stream.write(json.dumps({'args': sys.argv[1:],
                            'has_dataverse_token': bool(os.environ.get('DATAVERSE_TOKEN'))}) + '\\n')
sys.exit(int(os.environ['TEST_EXIT_CODE']))
''')
    interpreter.chmod(0o700)
    env = {key: value for key, value in os.environ.items() if key not in {"DATAVERSE_TOKEN", "HF_TOKEN"}}
    env.update(ANYHAND_PYTHON=str(interpreter), TEST_CAPTURE=str(capture), TEST_EXIT_CODE=str(exit_code))
    if token:
        env["DATAVERSE_TOKEN"] = token
    result = subprocess.run(["bash", str(SCRIPT), *args, "--config", str(config)],
                            env=env, capture_output=True, text=True, timeout=20)
    calls = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
    return result, calls, config


def test_launcher_forwards_spaced_paths_limit_flags_and_exit_code(tmp_path):
    result, calls, config = invoke(tmp_path, ["run", "--max-bundles", "1", "--no-progress"], exit_code=2)
    assert result.returncode == 2
    assert calls == [{"args": ["-u", "-m", "anyhand_toolkit.transfer", "run", "--max-bundles", "1",
                               "--no-progress", "--config", str(config)], "has_dataverse_token": False}]


def test_draft_without_token_fails_noninteractive_with_actionable_message(tmp_path):
    result, calls, _ = invoke(tmp_path, ["discover"], draft=True)
    assert result.returncode == 1
    assert "DATAVERSE_TOKEN" in result.stderr and "tmux" in result.stderr
    assert not calls


def test_existing_draft_token_is_forwarded_without_printing_it(tmp_path):
    token = "dummy-local-token-for-test"
    result, calls, _ = invoke(tmp_path, ["discover"], draft=True, token=token)
    assert result.returncode == 0
    assert calls[0]["has_dataverse_token"]
    assert token not in result.stdout + result.stderr


def test_reset_dry_run_forwards_flags_without_requesting_credentials(tmp_path):
    result, calls, _ = invoke(tmp_path, ["reset-smoke", "--max-bundles", "1", "--delete-hf-files", "--dry-run"], draft=True)
    assert result.returncode == 0
    assert calls[0]["args"][3:9] == ["reset-smoke", "--max-bundles", "1", "--delete-hf-files", "--dry-run", "--config"]
