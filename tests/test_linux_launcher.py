"""Exercise Bash argument/credential handling without network calls."""

import json
import os
from pathlib import Path
import subprocess
import sys
import shutil
import pytest


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux Bash launcher")
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "linux" / "migrate.sh"
TEST_SCRIPT = SCRIPT.with_name("migrate-test.sh")


def invoke(tmp_path, args, *, draft=False, token=None, exit_code=0, script=SCRIPT, explicit_config=True):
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
    command = ["bash", str(script), *args]
    if explicit_config:
        command += ["--config", str(config)]
    result = subprocess.run(command,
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


def test_test_launcher_routes_smoke_to_test_module_and_preserves_exit_code(tmp_path):
    result, calls, config = invoke(tmp_path, ["run", "--max-bundles", "1", "--no-progress"],
                                   script=TEST_SCRIPT, exit_code=2)
    assert result.returncode == 2
    assert calls[0]["args"] == ["-u", "-m", "anyhand_toolkit.test_transfer", "run", "--max-bundles", "1",
                                 "--no-progress", "--config", str(config)]


@pytest.mark.parametrize("action", ["prepare-readme", "publish-readme"])
def test_test_launcher_supports_separate_readme_actions(tmp_path, action):
    result, calls, _ = invoke(tmp_path, [action], draft=True, script=TEST_SCRIPT)
    assert result.returncode == 0
    assert calls[0]["args"][1:4] == ["-m", "anyhand_toolkit.test_transfer", action]
    assert not calls[0]["has_dataverse_token"]


def test_test_launcher_default_profile_is_linux_and_preserves_existing_config(tmp_path):
    root = tmp_path/"toolkit with spaces"
    scripts = root/"scripts/linux"
    scripts.mkdir(parents=True)
    shutil.copyfile(SCRIPT, scripts/"migrate.sh")
    shutil.copyfile(TEST_SCRIPT, scripts/"migrate-test.sh")
    example = dict(version="1.0", target_split="test", work_dir="transfer-work/test", pool_size=1)
    (root/"transfer.test.linux.example.json").write_text(json.dumps(example))
    result, calls, _ = invoke(tmp_path, ["status"], script=scripts/"migrate-test.sh", explicit_config=False)
    assert result.returncode == 0
    local = root/"transfer.test.linux.local.json"
    assert json.loads(local.read_text()) == example
    assert calls[0]["args"][-2:] == ["--config", str(local)]
    custom = {**example, "work_dir": "/custom/cache"}
    local.write_text(json.dumps(custom))
    result, _, _ = invoke(tmp_path, ["status"], script=scripts/"migrate-test.sh", explicit_config=False)
    assert result.returncode == 0
    assert json.loads(local.read_text()) == custom
