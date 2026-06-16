import json
import os
from pathlib import Path

import cv2
import numpy as np
import projectaria_tools.core.mps as mps
from loguru import logger
from projectaria_tools.core import calibration, data_provider
from projectaria_tools.core.mps.utils import get_nearest_pose


ARIA_INTRINSICS = np.array([[150.0, 0.0, 255.5], [0.0, 150.0, 255.5], [0.0, 0.0, 1.0]])


def get_ego_aria_cam_name(take):
    ego_cam_names = [cam for cam in take["frame_aligned_videos"].keys() if "aria" in cam.lower()]
    if len(ego_cam_names) != 1:
        raise RuntimeError(f"Found {len(ego_cam_names)} Aria videos in {take['take_name']}")
    return ego_cam_names[0]


def get_ego_rgb_name(take):
    ego_cam = get_ego_aria_cam_name(take)
    rel_path = take["frame_aligned_videos"][ego_cam]["rgb"]["relative_path"]
    return ego_cam, Path(rel_path).name


def get_ego_rgb_path(data_dir, take):
    ego_cam, _ = get_ego_rgb_name(take)
    rel_path = take["frame_aligned_videos"][ego_cam]["rgb"]["relative_path"]
    root_path = Path(data_dir) / take["root_dir"] / rel_path
    lowres_path = Path(str(root_path).replace("frame_aligned_videos", "frame_aligned_videos/downscaled/448"))
    if lowres_path.exists():
        return lowres_path
    return root_path


def get_video_meta(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return {
        "height": int(height),
        "width": int(width),
        "num_frames": nframes,
        "fps": fps,
        "duration": nframes / fps if fps else 0,
    }


def upscale_ego_image(image):
    if tuple(image.shape[:2]) == (448, 448):
        return cv2.resize(image, (1408, 1408), interpolation=cv2.INTER_LINEAR)
    return image


def get_aria_intrinsics_extrinsics_and_calib(data_dir, take_name, ego_cam):
    rgb_stream_label = "camera-rgb"
    stored_extri_path = Path(data_dir) / "ee4d_motion" / take_name / "aria_extrinsics.json"
    take_dir = Path(data_dir) / "takes" / take_name
    vrs_file = take_dir / f"{ego_cam}_noimagestreams.vrs"
    if not vrs_file.exists():
        raise FileNotFoundError(f"VRS file not found: {vrs_file}")

    vrs_data_provider = data_provider.create_vrs_data_provider(str(vrs_file))
    device_calibration = vrs_data_provider.get_device_calibration()
    src_calib = device_calibration.get_camera_calib(rgb_stream_label)

    proj_params = src_calib.projection_params()
    proj_params[0] /= 2
    proj_params[1] = (proj_params[1] - 0.5 - 32) / 2
    proj_params[2] = (proj_params[2] - 0.5 - 32) / 2
    src_calib = calibration.CameraCalibration(
        src_calib.get_label(),
        src_calib.model_name(),
        proj_params,
        src_calib.get_transform_device_camera(),
        src_calib.get_image_size()[0],
        src_calib.get_image_size()[1],
        src_calib.get_valid_radius(),
        src_calib.get_max_solid_angle(),
        src_calib.get_serial_number(),
    )

    if stored_extri_path.exists():
        with open(stored_extri_path, encoding="utf-8") as f:
            extri = json.load(f)
        extri = {int(k): np.array(v) for k, v in extri.items()}
    else:
        stored_extri_path.parent.mkdir(parents=True, exist_ok=True)
        t_device_rgb_camera = src_calib.get_transform_device_camera()
        closed_loop_path = take_dir / "trajectory" / "closed_loop_trajectory.csv"
        closed_loop_traj = mps.read_closed_loop_trajectory(str(closed_loop_path))
        start_ns = int(closed_loop_traj[0].tracking_timestamp.total_seconds() * 1e9)
        end_ns = int(closed_loop_traj[-1].tracking_timestamp.total_seconds() * 1e9)

        extri = {}
        for fidx, cur_ns in enumerate(np.arange(start_ns + 1, end_ns + 1, 1e9 / 30.005)):
            pose_info = get_nearest_pose(closed_loop_traj, cur_ns)
            t_world_device = pose_info.transform_world_device
            t_world_rgb_camera = t_world_device @ t_device_rgb_camera
            extri[fidx] = np.linalg.inv(t_world_rgb_camera.to_matrix())[:3, :4]

        extri_to_store = {k: np.round(v, 6).tolist() for k, v in extri.items()}
        with open(stored_extri_path, "w", encoding="utf-8") as f:
            json.dump(extri_to_store, f)
        logger.info(f"Stored Aria extrinsics in {stored_extri_path}")

    return ARIA_INTRINSICS.copy(), extri, src_calib


def undistort_aria(image_array, aria_calib):
    sensor_name, focal_length, size = "camera-rgb", 150, 512
    dst_calib = calibration.get_linear_camera_calibration(size, size, focal_length, sensor_name)
    return calibration.distort_by_calibration(image_array, dst_calib, aria_calib)

