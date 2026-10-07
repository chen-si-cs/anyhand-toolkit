"""Developer check: run the notebook against a supplied local standard shard.

    python scripts/execute_notebook.py /path/to/000000.tar

Writes an executed copy under outputs/, leaving the portable notebook unchanged.
"""

import argparse
import os
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    shard = Path(args.shard).resolve()
    if not shard.is_file():
        raise FileNotFoundError(shard)
    os.environ["ANYHAND_SHARD"] = str(shard)
    os.environ["PYTHONPATH"] = str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    nb = nbformat.read(root / "notebooks" / "01_explore_anyhand.ipynb", as_version=4)
    # Ensure the notebook uses the same interpreter as this checker, without
    # installing/changing a system-wide Jupyter kernel.
    from jupyter_client import KernelManager
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    NotebookClient(nb, timeout=180, km=manager, resources={"metadata": {"path": str(root)}}).execute()
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    destination = output / "01_explore_anyhand_executed.ipynb"
    nbformat.write(nb, destination)
    print(destination)


if __name__ == "__main__":
    main()

