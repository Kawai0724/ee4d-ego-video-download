import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import smplx
import torch
from loguru import logger


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from ee4d_tools.aria_ego import (  # noqa: E402
    get_aria_intrinsics_extrinsics_and_calib,
    get_ego_aria_cam_name,
    get_ego_rgb_path,
    get_video_meta,
    undistort_aria,
    upscale_ego_image,
)
from ee4d_tools.pca_conversions import pca_to_matrix  # noqa: E402
from ee4d_tools.render import Renderer  # noqa: E402
from ee4d_tools.rotation_conversions import rotation_6d_to_matrix  # noqa: E402
from ee4d_tools.tensor import dcn, to_tensor  # noqa: E402
from ee4d_tools.video import SequentialVideoReader  # noqa: E402
from ee4d_tools.vis import put_text_on_img  # noqa: E402


def get_smpl(smpl_data_dir, smpl_type="smplx"):
    smpl_path = Path(smpl_data_dir) / smpl_type
    if not smpl_path.exists():
        raise FileNotFoundError(f"SMPL-X path not found: {smpl_path}")
    return smplx.SMPLXLayer(
        str(smpl_path),
        gender="NEUTRAL",
        use_pca=True,
        num_pca_comps=12,
    )


def project_torch(pred_kp3d, intri, extri):
    cam_kp3d = (extri[:, :3] @ pred_kp3d.T).T + extri[:, 3]
    cam_kp2d = (intri @ cam_kp3d.T).T
    return cam_kp2d[:, :2] / (cam_kp2d[:, 2:] + 1.0e-9)


def forward_pass(smpl, smpl_params):
    smpl_input = {key: value for key, value in smpl_params.items()}
    smpl_input["body_pose"] = rotation_6d_to_matrix(smpl_input["body_pose"])
    smpl_input["global_orient"] = rotation_6d_to_matrix(smpl_input["global_orient"])
    if "left_hand_pose" in smpl_input:
        smpl_input["left_hand_pose"] = pca_to_matrix(smpl_input["left_hand_pose"], smpl.left_hand_components)
    if "right_hand_pose" in smpl_input:
        smpl_input["right_hand_pose"] = pca_to_matrix(smpl_input["right_hand_pose"], smpl.right_hand_components)
    smpl_input = {key: value[None] for key, value in smpl_input.items()}
    with torch.no_grad():
        smpl_output = smpl.forward(**smpl_input)
    return smpl_output.vertices[0]


def viz_smpl(smpl_params, smpl, image, intri, extri, renderer):
    smpl_params = {key: value.detach() for key, value in smpl_params.items()}
    pred_vertices = forward_pass(smpl, smpl_params)
    vis_img = renderer.image_render(
        dcn(pred_vertices),
        smpl.faces,
        image=image,
        camera_intrinsics=dcn(intri).copy(),
        camera_extrinsics=dcn(extri),
        alpha=0.75,
    )
    return np.rot90(vis_img, -1).copy()


def load_take_metadata(data_dir, take_name):
    takes_path = Path(data_dir) / "takes.json"
    with open(takes_path, encoding="utf-8") as f:
        takes = {take["take_name"]: take for take in json.load(f)}
    if take_name not in takes:
        raise KeyError(f"{take_name} not found in {takes_path}")
    return takes[take_name]


def main():
    parser = argparse.ArgumentParser(description="Quick ego-only EE4D SMPL-X overlay visualization.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--take_name", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--max_frames", type=int, default=100)
    parser.add_argument("--fps", type=int, choices=[10, 30], default=10)
    parser.add_argument("--smpl_data_dir", default=os.environ.get("SMPL_DATA_DIR", "smpl_data"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(out_dir)
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    take = load_take_metadata(args.data_dir, args.take_name)
    ego_cam = get_ego_aria_cam_name(take)
    video_path = get_ego_rgb_path(args.data_dir, take)
    video_meta = get_video_meta(video_path)
    if video_meta is None:
        raise FileNotFoundError(f"Cannot open ego video: {video_path}")
    logger.info(f"Using ego video {video_path} ({video_meta['num_frames']} frames)")

    ego_intri, ego_extri, ego_calib = get_aria_intrinsics_extrinsics_and_calib(args.data_dir, args.take_name, ego_cam)
    frame_ids = sorted(frame for frame in ego_extri.keys() if frame < video_meta["num_frames"])
    if args.fps == 10:
        frame_ids = frame_ids[::3]
    if args.max_frames > 0:
        frame_ids = frame_ids[: args.max_frames]
    logger.info(f"Rendering {len(frame_ids)} ego frames at {args.fps} fps")

    optim_results = joblib.load(f"{args.data_dir}/ee4d_motion/{args.take_name}/multiview_optim_2.pkl")
    optim_results = to_tensor(optim_results)
    smpl = get_smpl(args.smpl_data_dir)
    renderer = Renderer()

    reader = SequentialVideoReader(video_path)
    for frame_idx in frame_ids:
        logger.info(f"{args.take_name} {frame_idx}")

        rgb = np.array(reader.get_frame(frame_idx)).astype(np.float32) / 255.0
        rgb = upscale_ego_image(rgb)
        rgb = np.rot90(rgb, 1, (0, 1)).copy()
        image = undistort_aria((rgb * 255).astype(np.uint8), ego_calib)

        if frame_idx not in optim_results or "final_smpl_params" not in optim_results[frame_idx]:
            logger.warning(f"{args.take_name} {frame_idx}. final_smpl_params not found.")
            final_viz = np.rot90(image, -1).copy()
        else:
            final_viz = viz_smpl(
                optim_results[frame_idx]["final_smpl_params"],
                smpl,
                image,
                ego_intri,
                ego_extri[frame_idx],
                renderer,
            )

        final_viz = put_text_on_img(final_viz, f"{frame_idx}")
        cv2.imwrite(str(out_dir / f"{ego_cam}_{frame_idx:06d}.jpg"), final_viz[..., ::-1])

    reader.close()
    cmd = (
        f"ffmpeg -y -framerate {args.fps} -pattern_type glob "
        f"-i '{out_dir}/{ego_cam}_*.jpg' -c:v libx264 -pix_fmt yuv420p '{out_dir}/{ego_cam}.mp4'"
    )
    print(cmd)
    os.system(cmd)
    os.sync()
    for jpg in out_dir.glob(f"{ego_cam}_*.jpg"):
        jpg.unlink()


if __name__ == "__main__":
    main()
