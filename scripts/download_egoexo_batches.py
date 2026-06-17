import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def read_lines(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def batched(items, batch_size):
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]


def main():
    parser = argparse.ArgumentParser(description="Download EgoExo4D parts for EE4D take_uids in batches.")
    parser.add_argument("--uids_file", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--parts", nargs="+", default=["takes", "take_trajectory", "take_vrs_noimagestream"])
    parser.add_argument("--views", nargs="+", choices=["ego", "exo"], default=["ego"])
    parser.add_argument("--release", default="v2")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--chunk_size", type=int, default=10)
    parser.add_argument("--egoexo_bin", default=None)
    parser.add_argument("--s3_profile", default=None)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--clean_after_batch",
        "--clean-after-batch",
        action="store_true",
        help="After each successful egoexo batch, delete non-ego-RGB mp4 files from --out_dir.",
    )
    parser.add_argument(
        "--data_dir",
        default=None,
        help="Dataset root containing takes.json. Required with --clean-after-batch.",
    )
    args = parser.parse_args()

    egoexo = args.egoexo_bin or shutil.which("egoexo")
    if egoexo is None:
        raise RuntimeError("Could not find egoexo. Activate the environment that installed ego4d.")
    if args.clean_after_batch and args.data_dir is None:
        raise RuntimeError("--data_dir is required when using --clean-after-batch.")

    uids = read_lines(args.uids_file)
    if not uids:
        raise RuntimeError(f"No UIDs found in {args.uids_file}")

    clean_script = Path(__file__).with_name("clean_keep_ego.py")
    total = (len(uids) + args.chunk_size - 1) // args.chunk_size
    for batch_idx, uid_batch in enumerate(batched(uids, args.chunk_size), start=1):
        cmd = [
            egoexo,
            "-o",
            args.out_dir,
            "--release",
            args.release,
            "--parts",
            *args.parts,
            "--views",
            *args.views,
            "--uids",
            *uid_batch,
            "--num_workers",
            str(args.num_workers),
        ]
        if args.s3_profile:
            cmd.extend(["--s3_profile", args.s3_profile])
        if args.yes:
            cmd.append("-y")

        print(f"[{batch_idx}/{total}] {len(uid_batch)} UIDs")
        print(" ".join(cmd[:24]) + (" ..." if len(cmd) > 24 else ""))
        if not args.dry_run:
            subprocess.run(cmd, check=True)
            if args.clean_after_batch:
                clean_cmd = [
                    sys.executable,
                    str(clean_script),
                    "--data_dir",
                    args.data_dir,
                    "--video_dirs",
                    args.out_dir,
                    "--delete",
                ]
                print(f"[{batch_idx}/{total}] Cleaning non-ego-RGB videos")
                subprocess.run(clean_cmd, check=True)


if __name__ == "__main__":
    main()
