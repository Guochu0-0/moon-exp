"""Convert the official IHN corner shifts to Moon-v2 annotation coordinates."""
import numpy as np
import torch
from kornia.geometry import get_perspective_transform, warp_perspective

from workbench import protocol


def corners_to_homography(offsets, size):
    edge = size - 1
    corners = offsets.new_tensor([[0, 0], [edge, 0], [0, edge], [edge, edge]])
    source = corners.expand(len(offsets), -1, -1).contiguous()
    return get_perspective_transform(source, source + offsets)


def original_homography(matrix, size, original_size):
    # Moon coordinates start at the patch boundary. OpenCV resize and IHN
    # index the centers of their output pixels with integers.
    scale = size / original_size
    resize = np.array([[scale, 0, -0.5], [0, scale, -0.5], [0, 0, 1]])
    return np.linalg.solve(resize, np.asarray(matrix, dtype=np.float64) @ resize)


def matrix_failure(matrix):
    if not np.isfinite(matrix).all():
        return "non_finite_homography"
    scale = np.abs(matrix).max()
    if scale == 0 or np.linalg.matrix_rank(matrix / scale) != 3:
        return "singular_homography"
    return None


def corner_displacement(matrix, original_size):
    """Mean corner displacement in original px, or None for an invalid whole patch."""
    corners = np.array([[0, 0], [original_size, 0], [0, original_size],
                        [original_size, original_size]])
    w = corners @ matrix[2, :2] + matrix[2, 2]
    eps = 1e-12 * np.abs(matrix).max()
    if not (np.all(w > eps) or np.all(w < -eps)):
        return None
    displaced = protocol.project(matrix, corners)
    if not np.isfinite(displaced).all():
        return None
    return float(np.linalg.norm(displaced - corners, axis=1).mean())


def verify_coordinates(official_flow):
    size = 128
    shift = torch.tensor([[[5.0, -3.0]] * 4])
    matrix = corners_to_homography(shift, size)
    optical = torch.zeros(1, 1, size, size)
    optical[0, 0, 50, 50] = 1
    warped = warp_perspective(optical, matrix, (size, size))
    assert np.unravel_index(int(warped.argmax()), (size, size)) == (47, 55)
    original = original_homography(matrix[0].numpy(), size, 512)
    np.testing.assert_allclose(protocol.project(original, [[202, 202]]), [[222, 190]], atol=1e-3)

    # Different shifts on every corner also distinguish a transposed corner order.
    shift = torch.tensor([[[1.0, -2.0], [5.0, 1.0], [-3.0, 7.0], [2.0, -4.0]]])
    disp = shift.reshape(1, 2, 2, 2).permute(0, 3, 1, 2)
    coords, _ = official_flow.initialize_flow(optical, downsample=4)
    flow = official_flow.disp_to_flow(disp, coords, downsample=4)
    linear_corners = [[0, 0], [31, 0], [0, 31], [31, 31]]
    projected = torch.stack([flow[0, :, y, x] for x, y in linear_corners])
    torch.testing.assert_close(projected, torch.tensor(linear_corners) + shift[0] / 4)

    matrix = corners_to_homography(shift, size)[0].numpy()
    corners = np.array([[0, 0], [127, 0], [0, 127], [127, 127]])
    np.testing.assert_allclose(protocol.project(matrix, corners), corners + shift[0].numpy(), atol=2e-5)
    points = np.array([[10.5, 20.5], [104.5, 49.5], [498.5, 358.5]])
    expected = (protocol.project(matrix, points / 4 - 0.5) + 0.5) * 4
    np.testing.assert_allclose(protocol.project(original_homography(matrix, size, 512), points), expected)

    affine = np.array([[0.98, 0.03, 2], [-0.02, 1.01, 3]])
    as_homography = np.vstack((affine, [0, 0, 1]))
    np.testing.assert_allclose(protocol.pair_error(as_homography, points, points),
                               protocol.pair_error(affine, points, points))
    invalid = np.array([[1, 0, 0], [0, 1, 0], [1, 0, -10.5]])
    assert np.isinf(protocol.pair_error(invalid, points, points))
    assert corner_displacement(invalid, 512) is None
