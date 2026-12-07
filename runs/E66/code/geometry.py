"""AltO 整数像素中心与 Moon 检查点坐标之间的换算。"""
import numpy as np

from workbench.protocol import project

ORIGINAL_SIZE = 512
CORNERS = np.array([[0, 0], [ORIGINAL_SIZE, 0], [0, ORIGINAL_SIZE], [ORIGINAL_SIZE, ORIGINAL_SIZE]])


def original_homography(matrix, image_size):
    scale = image_size / ORIGINAL_SIZE
    # 原网格角点原点 → 缩小后整数中心。两侧 patch 的尺寸相同。
    resize = np.array([[scale, 0, -0.5], [0, scale, -0.5], [0, 0, 1]])
    return np.linalg.solve(resize, np.asarray(matrix, dtype=np.float64) @ resize)


def invalid_matrix(matrix):
    if not np.isfinite(matrix).all():
        return "non_finite"
    if np.linalg.matrix_rank(matrix) != 3:
        return "singular_homography"
    return None


def corner_displacement(matrix):
    """四角到预测位置的平均位移。投影极点穿过 patch 时无效。"""
    denominators = CORNERS @ matrix[2, :2] + matrix[2, 2]
    if np.min(denominators) <= 0 <= np.max(denominators):
        return None
    displaced = project(matrix, CORNERS)
    if not np.isfinite(displaced).all():
        return None
    return float(np.linalg.norm(displaced - CORNERS, axis=1).mean())


def verify_coordinates(geometry, torch):
    """通过官方 warp 验证 H 的方向，并复核原网格换算与仿射评分。"""
    from workbench.protocol import pair_error

    offset = torch.tensor([[[5.0, -3.0]] * 4])
    H = geometry.get_batch_homography_from_corners_offset(128, 128, offset)
    sar = torch.zeros(1, 1, 128, 128)
    sar[0, 0, 47, 55] = 1
    warped = geometry.get_batch_warped_image_from_homography(sar, H)
    assert np.unravel_index(int(warped.argmax()), (128, 128)) == (50, 50)
    original = original_homography(H[0].numpy(), 128)
    np.testing.assert_allclose(project(original, [[202, 202]]), [[222, 190]], atol=1e-3)

    points = np.array([[10.5, 20.5], [104.5, 49.5], [498.5, 358.5]])
    network = np.array([[0.91, -0.07, 3.0], [0.11, 1.03, -2.0], [0.001, -0.002, 1.0]])
    shrunk = points / 4 - 0.5
    homogeneous = np.column_stack((shrunk, np.ones(len(points)))) @ network.T
    expected = (homogeneous[:, :2] / homogeneous[:, 2:] + 0.5) * 4
    np.testing.assert_allclose(project(original_homography(network, 128), points), expected)

    affine = np.array([[0.98, 0.03, 2], [-0.02, 1.01, 3]])
    as_homography = np.vstack((affine, [0, 0, 1]))
    np.testing.assert_allclose(pair_error(as_homography, points, points), pair_error(affine, points, points))
