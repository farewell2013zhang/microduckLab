"""CPU replacement for SAM 2's CUDA-only connected-components kernel (sam2._C.get_connected_componnets),
so its own post-processing (fill small holes, remove small sprinkles) runs on this Mac. Same contract:
input (N, 1, H, W) binary tensor -> labels and per-pixel component areas, 8-connectivity.
Import this module before running SAM 2."""
import cv2
import numpy as np
import torch
import sam2.utils.misc as misc


def get_connected_components(mask):
    m = mask.to(torch.uint8).cpu().numpy()
    labels = np.zeros(m.shape, np.int32)
    counts = np.zeros(m.shape, np.int32)
    for i in range(m.shape[0]):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m[i, 0], connectivity=8)
        labels[i, 0] = lab
        area = stats[:, cv2.CC_STAT_AREA].astype(np.int32)
        area[0] = 0
        counts[i, 0] = area[lab]
    return torch.from_numpy(labels).to(mask.device), torch.from_numpy(counts).to(mask.device)


misc.get_connected_components = get_connected_components
