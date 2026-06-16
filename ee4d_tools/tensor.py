import numpy as np
import torch


def dcn(value):
    if isinstance(value, np.ndarray):
        return value
    return value.detach().cpu().numpy()


def recursive_apply(value, func):
    if isinstance(value, dict):
        return {k: recursive_apply(v, func) for k, v in value.items()}
    if isinstance(value, list):
        return [recursive_apply(v, func) for v in value]
    if isinstance(value, tuple):
        return tuple(recursive_apply(v, func) for v in value)
    return func(value)


def _to_tensor(value):
    if isinstance(value, str):
        return value
    if isinstance(value, torch.Tensor):
        return value.float()
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, np.ndarray) and value.dtype.type != np.str_:
        tensor = torch.from_numpy(value)
        return tensor.float() if tensor.dtype == torch.double else tensor
    return value


def to_tensor(value):
    return recursive_apply(value, _to_tensor)

