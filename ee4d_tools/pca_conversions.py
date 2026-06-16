import torch

from .rotation_conversions import axis_angle_to_matrix


def pca_to_matrix(hand_pose, hand_components):
    hand_pose = torch.einsum("...i,ij->...j", [hand_pose, hand_components])
    hand_pose = hand_pose.unflatten(-1, (15, 3))
    return axis_angle_to_matrix(hand_pose)

