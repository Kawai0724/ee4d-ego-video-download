import argparse
import json
import os
from pathlib import Path


def symlink(src, dst, force=False):
    src = Path(src)
    dst = Path(dst)
    if force and (dst.exists() or dst.is_symlink()):
        if dst.is_dir() and not dst.is_symlink():
            raise RuntimeError(f"Refusing to replace real directory: {dst}")
        dst.unlink()
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def load_takes(takes_json):
    with open(takes_json, "r", encoding="utf-8") as f:
        return {take["take_name"]: take for take in json.load(f)}


def ego_rgb_info(take_meta):
    ego_cam = next(cam for cam in take_meta["frame_aligned_videos"] if "aria" in cam.lower())
    rel_path = take_meta["frame_aligned_videos"][ego_cam]["rgb"]["relative_path"]
    return ego_cam, Path(rel_path).name


def main():
    parser = argparse.ArgumentParser(description="Prepare the EE4D/EgoExo4D directory layout.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--annotations_dir", required=True)
    parser.add_argument("--videos_dir", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    annotations_dir = Path(args.annotations_dir)
    videos_dir = Path(args.videos_dir)

    takes_json = annotations_dir / "takes.json"
    if not takes_json.exists():
        raise FileNotFoundError(takes_json)

    symlink(takes_json, data_dir / "takes.json", force=args.force)
    symlink(videos_dir / "takes", data_dir / "takes", force=args.force)

    takes = load_takes(takes_json)
    made = 0
    for take_dir in sorted((videos_dir / "takes").glob("*")):
        if not take_dir.is_dir() or take_dir.name not in takes:
            continue
        _, ego_rgb = ego_rgb_info(takes[take_dir.name])
        lowres = take_dir / "frame_aligned_videos" / "downscaled" / "448" / ego_rgb
        root_video = take_dir / "frame_aligned_videos" / ego_rgb
        if lowres.exists() and not root_video.exists():
            symlink(lowres, root_video, force=False)
            made += 1
    print(f"Prepared {data_dir}")
    print(f"Created {made} root-level ego video symlinks for lowres mode.")


if __name__ == "__main__":
    main()
