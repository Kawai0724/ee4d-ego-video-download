import argparse
import json
import os
import re
import zipfile
from pathlib import Path


SEQ_RE = re.compile(rb"([A-Za-z0-9][A-Za-z0-9_\-]*___[0-9]+___[0-9]+)")


def find_takes_json(data_dir):
    candidates = [
        Path(data_dir) / "takes.json",
        Path(data_dir) / "annotations" / "takes.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not find takes.json under {data_dir}")


def load_takes(data_dir):
    with open(find_takes_json(data_dir), "r", encoding="utf-8") as f:
        takes = json.load(f)
    return {take["take_name"]: take for take in takes}


def torch_load_names(pt_path):
    import torch

    data = torch.load(pt_path, map_location="cpu", weights_only=False)
    return {seq_name.split("___")[0] for seq_name in data.keys()}


def zip_scan_names(pt_path):
    names = set()
    with zipfile.ZipFile(pt_path, "r") as zf:
        for member in zf.namelist():
            if not member.endswith("data.pkl"):
                continue
            payload = zf.read(member)
            for match in SEQ_RE.findall(payload):
                names.add(match.decode("utf-8").split("___")[0])
    if not names:
        raise RuntimeError(f"No take names found by zip scan: {pt_path}")
    return names


def names_from_processed(data_dir, split):
    pt_path = Path(data_dir) / "uniegomotion" / f"ee_{split}.pt"
    if not pt_path.exists():
        raise FileNotFoundError(pt_path)
    try:
        return torch_load_names(pt_path)
    except Exception as exc:
        print(f"torch.load failed for {pt_path}: {exc}")
        print("Falling back to zip scan.")
        return zip_scan_names(pt_path)


def names_from_raw(data_dir):
    raw_dir = Path(data_dir) / "ee4d_motion"
    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    return {path.name for path in raw_dir.iterdir() if path.is_dir()}


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_split(out_dir, prefix, split, names, takes_by_name):
    missing = sorted(names - set(takes_by_name))
    if missing:
        raise RuntimeError(f"{len(missing)} take names missing from takes.json. First: {missing[:5]}")

    names = sorted(names)
    uids = [takes_by_name[name]["take_uid"] for name in names]
    write_lines(out_dir / f"{prefix}_{split}_take_names.txt", names)
    write_lines(out_dir / f"{prefix}_{split}_take_uids.txt", uids)
    print(f"{split}: {len(names)} takes")
    return names, uids


def main():
    parser = argparse.ArgumentParser(description="Export take name / uid lists for EE4D video downloads.")
    parser.add_argument("--data_dir", required=True, help="Directory containing takes.json and EE4D data.")
    parser.add_argument("--out_dir", required=True, help="Directory for output txt files.")
    parser.add_argument("--source", choices=["processed", "raw"], default="processed")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    parser.add_argument("--prefix", default="processed")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    takes_by_name = load_takes(data_dir)

    all_names = []
    all_uids = []
    if args.source == "processed":
        for split in args.splits:
            names = names_from_processed(data_dir, split)
            names_out, uids_out = export_split(out_dir, args.prefix, split, names, takes_by_name)
            all_names.extend(names_out)
            all_uids.extend(uids_out)
    else:
        names = names_from_raw(data_dir)
        names_out, uids_out = export_split(out_dir, args.prefix, "raw", names, takes_by_name)
        all_names.extend(names_out)
        all_uids.extend(uids_out)

    merged = sorted(set(zip(all_names, all_uids)))
    write_lines(out_dir / f"{args.prefix}_take_names.txt", [name for name, _ in merged])
    write_lines(out_dir / f"{args.prefix}_take_uids.txt", [uid for _, uid in merged])
    print(f"all: {len(merged)} unique takes")


if __name__ == "__main__":
    main()

