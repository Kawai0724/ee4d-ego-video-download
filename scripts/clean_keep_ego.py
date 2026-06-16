import argparse
import json
import shutil
from pathlib import Path


def load_takes(data_dir):
    candidates = [Path(data_dir) / "takes.json", Path(data_dir) / "annotations" / "takes.json"]
    for path in candidates:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return {take["take_name"]: take for take in json.load(f)}
    raise FileNotFoundError(f"Could not find takes.json under {data_dir}")


def ego_rgb_name(take_meta):
    ego_cam = next(cam for cam in take_meta["frame_aligned_videos"] if "aria" in cam.lower())
    return Path(take_meta["frame_aligned_videos"][ego_cam]["rgb"]["relative_path"]).name


def remove_path(path, delete):
    if not delete:
        print(f"DRY-RUN remove {path}")
        return 0
    size = 0
    try:
        if path.exists() and not path.is_symlink():
            size = path.stat().st_size
    except FileNotFoundError:
        pass
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
    print(f"removed {path}")
    return size


def main():
    parser = argparse.ArgumentParser(description="Remove non-ego videos from EgoExo4D downloads.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--video_dirs", nargs="+", required=True)
    parser.add_argument("--delete", action="store_true", help="Actually delete. Without this flag, only print.")
    args = parser.parse_args()

    takes = load_takes(args.data_dir)
    total_removed = 0
    removed_bytes = 0

    for video_dir in [Path(x) for x in args.video_dirs]:
        takes_dir = video_dir / "takes"
        if not takes_dir.exists():
            continue
        for take_dir in sorted(path for path in takes_dir.iterdir() if path.is_dir()):
            if take_dir.name not in takes:
                continue
            keep_name = ego_rgb_name(takes[take_dir.name])
            for path in sorted(take_dir.rglob("*")):
                if not (path.is_file() or path.is_symlink()):
                    continue
                if path.name.endswith(".mp4") or ".mp4." in path.name:
                    if path.name == keep_name:
                        print(f"keep {path}")
                    else:
                        removed_bytes += remove_path(path, args.delete)
                        total_removed += 1

    print(f"removed_count={total_removed}")
    print(f"removed_bytes={removed_bytes}")
    if not args.delete:
        print("Dry run only. Add --delete to remove files.")


if __name__ == "__main__":
    main()

