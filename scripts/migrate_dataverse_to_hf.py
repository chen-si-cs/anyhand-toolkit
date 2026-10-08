"""Windows/Linux command wrapper; install the toolkit's [transfer] extra first.

    python scripts/migrate_dataverse_to_hf.py discover --config transfer.local.json
    python scripts/migrate_dataverse_to_hf.py run --config transfer.local.json
"""

from anyhand_toolkit.transfer import cli_main

if __name__ == "__main__":
    raise SystemExit(cli_main())
