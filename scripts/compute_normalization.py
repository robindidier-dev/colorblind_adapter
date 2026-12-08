# compute_normalization.py
# Role: Compute channel statistics from training scenes only.

import numpy as np

from src.config import ARTIFACTS_DIR, NORMALIZATION_PATH
from src.dataset import CVDDataset, split_indices, split_scenes


def main():
    dataset = CVDDataset()
    indices = split_indices(dataset, split_scenes(dataset.manifest)[0])
    xyz_sum = np.zeros(3, dtype=np.float64)
    xyz_square_sum = np.zeros(3, dtype=np.float64)
    lms_sum = np.zeros(3, dtype=np.float64)
    lms_square_sum = np.zeros(3, dtype=np.float64)
    normal_xx = np.zeros((3, 3), dtype=np.float64)
    normal_yx = np.zeros((3, 3), dtype=np.float64)
    pixels = 0
    for count, index in enumerate(indices, 1):
        sample = dataset[index]
        xyz = sample["xyz"].astype(np.float64)
        lms = sample["target_lms"].astype(np.float64)
        xyz_sum += xyz.sum(axis=(1, 2))
        xyz_square_sum += (xyz*xyz).sum(axis=(1, 2))
        lms_sum += lms.sum(axis=(1, 2))
        lms_square_sum += (lms*lms).sum(axis=(1, 2))
        if sample["condition"] == 0:
            xyz_pixels = xyz.reshape(3, -1)
            lms_pixels = lms.reshape(3, -1)
            normal_xx += xyz_pixels@xyz_pixels.T
            normal_yx += lms_pixels@xyz_pixels.T
        pixels += xyz.shape[1]*xyz.shape[2]
        if count % 500 == 0:
            print(count, "/", len(indices))
    xyz_mean = xyz_sum/pixels
    lms_mean = lms_sum/pixels
    xyz_std = np.sqrt(xyz_square_sum/pixels - xyz_mean**2)
    lms_std = np.sqrt(lms_square_sum/pixels - lms_mean**2)
    normal_matrix = np.linalg.solve(normal_xx, normal_yx.T).T
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    np.savez(NORMALIZATION_PATH, xyz_mean=xyz_mean.astype(np.float32), xyz_std=xyz_std.astype(np.float32), lms_mean=lms_mean.astype(np.float32), lms_std=lms_std.astype(np.float32), normal_matrix=normal_matrix.astype(np.float32))
    print("XYZ mean", xyz_mean)
    print("XYZ std", xyz_std)
    print("LMS mean", lms_mean)
    print("LMS std", lms_std)
    print("Normal XYZ to LMS", normal_matrix)


if __name__ == "__main__":
    main()
