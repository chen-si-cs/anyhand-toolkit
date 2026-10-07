"""Command-line interface; failures return a nonzero status."""

import argparse
import json
from pathlib import Path
import sys
import tarfile
from .io import Shard, iter_samples
from .manifest import build_manifest, save_manifest, load_manifest, download_record, verify_record, unpack_bundle


def main(argv=None):
    parser = argparse.ArgumentParser(prog="anyhand", description="Access standard AnyHand TAR shards")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Show shard size, sample count, array shapes, and labels")
    inspect.add_argument("shard")
    inspect.add_argument("--key", default=None)
    validate = sub.add_parser("validate", help="Decode every sample, check shapes and depth units")
    validate.add_argument("shards", nargs="+")
    manifest = sub.add_parser("manifest", help="Build a checksummed release manifest")
    manifest.add_argument("shards", nargs="+")
    manifest.add_argument("--root", required=True)
    manifest.add_argument("--output", required=True)
    manifest.add_argument("--split")
    manifest.add_argument("--base-url", help="Direct-download directory, including /resolve/REVISION for HF")
    manifest.add_argument("--bundles", action="store_true", help="Hash outer bundles without counting samples")
    for name in ("download", "verify"):
        command = sub.add_parser(name, help="Download/verify manifest files" if name == "download" else "Verify manifest files")
        command.add_argument("manifest")
        command.add_argument("--root", required=True)
        command.add_argument("--split")
        command.add_argument("--limit", type=int, help="Select the first N shards after split filtering")
    unpack = sub.add_parser("unpack", help="Unpack a TAR-of-TARs Dataverse bundle")
    unpack.add_argument("bundle")
    unpack.add_argument("--output", required=True)
    preview = sub.add_parser("preview", help="Save a sample preview PNG and optional interactive 3D HTML")
    preview.add_argument("shard")
    preview.add_argument("--key")
    preview.add_argument("--output", required=True)
    preview.add_argument("--html")
    args = parser.parse_args(argv)
    try:
        if args.command in {"inspect", "preview"}:
            with Shard(args.shard) as shard:
                sample = shard[args.key if args.key is not None else 0]
                if args.command == "inspect":
                    payload = {"shard": str(shard.path), "samples": len(shard), "key": sample.key,
                               "rgb_shape": list(sample.rgb.shape),
                               "depth_dtype": str(sample.depth_raw.dtype) if sample.depth_raw is not None else None,
                               "mask_present": sample.mask is not None,
                               "annotations": [{k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                                                if hasattr(v, "shape") else v for k, v in a.items()}
                                               for a in sample.annotations]}
                    print(json.dumps(payload, indent=2))
                else:
                    import matplotlib
                    matplotlib.use("Agg")
                    from .visualization import plot_sample, plot_hand_3d
                    output = Path(args.output)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    fig = plot_sample(sample)
                    fig.savefig(output, dpi=150)
                    import matplotlib.pyplot as plt
                    plt.close(fig)
                    print(output)
                    if args.html:
                        html = Path(args.html)
                        html.parent.mkdir(parents=True, exist_ok=True)
                        plot_hand_3d(sample, point_cloud=True).write_html(html, include_plotlyjs=True)
                        print(html)
        elif args.command == "validate":
            count = 0
            for sample in iter_samples(args.shards):
                sample.depth_m
                for meta in sample.annotations:
                    import numpy as np
                    for name, shapes in (("keypoints_2d", {(21, 2), (21, 3)}),
                                         ("keypoints_3d", {(21, 3), (21, 4)})):
                        if name not in meta or np.shape(meta[name]) not in shapes:
                            raise ValueError(f"{sample.uid}: missing or invalid {name}")
                count += 1
            if count == 0:
                raise ValueError("No samples found")
            print(f"Validated {count} samples")
        elif args.command == "manifest":
            records = build_manifest(args.shards, args.root, split=args.split, base_url=args.base_url, bundles=args.bundles)
            save_manifest(args.output, records)
            print(f"Wrote {len(records)} shard records to {args.output}")
        elif args.command in {"download", "verify"}:
            records = load_manifest(args.manifest)
            if args.split:
                records = [r for r in records if r.split == args.split]
            if args.limit is not None:
                if args.limit < 1:
                    raise ValueError("--limit must be positive")
                records = records[:args.limit]
            if not records:
                raise ValueError("No manifest entries selected")
            operation = download_record if args.command == "download" else verify_record
            for index, record in enumerate(records, 1):
                print(f"[{index}/{len(records)}] {operation(record, args.root)}", flush=True)
        elif args.command == "unpack":
            for path in unpack_bundle(args.bundle, args.output):
                print(path)
    except (OSError, ValueError, KeyError, ImportError, tarfile.TarError) as exc:
        print(f"anyhand: {exc}", file=sys.stderr)
        return 1
    return 0

