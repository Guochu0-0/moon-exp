"""Retry the same AltO projective warp in float64 if its float32 inverse fails."""
import kornia
import torch


def install_warp_retry(geometry):
    corners_to_matrix = geometry.get_batch_homography_from_corners_offset
    warp = geometry.get_batch_warped_image_from_homography
    current = None

    def capture(height, width, offsets, global_offset=None):
        nonlocal current
        matrix = corners_to_matrix(height, width, offsets, global_offset)
        current = (matrix, height, width, offsets, global_offset)
        return matrix

    def retry(image, matrix):
        nonlocal current
        source, current = current, None
        try:
            return warp(image, matrix)
        except torch.linalg.LinAlgError as failure:
            if source is None or source[0] is not matrix:
                raise
            _, height, width, offsets, global_offset = source
            corners = geometry.gen_corners_torch(height, width).to(device=offsets.device, dtype=torch.float64)
            precise = geometry.get_batch_homography_from_pts_offsets(
                corners, offsets.reshape(-1, 4, 2).double(),
                None if global_offset is None else global_offset.double())
            inverse, info = torch.linalg.inv_ex(precise)
            if torch.any(info != 0) or not torch.isfinite(inverse).all():
                print(f"Float64 AltO warp is also singular: solver status {info.tolist()}", flush=True)
                raise failure
            print("AltO warp retried with float64 DLT and inverse", flush=True)
            return kornia.geometry.warp_perspective(image.double(), inverse, (height, width)).to(image.dtype)

    geometry.get_batch_homography_from_corners_offset = staticmethod(capture)
    geometry.get_batch_warped_image_from_homography = staticmethod(retry)


def verify_warp_retry(geometry):
    class RetryProbe(geometry):
        @staticmethod
        def get_batch_warped_image_from_homography(image, matrix):
            raise torch.linalg.LinAlgError("simulated float32 inversion failure")

    install_warp_retry(RetryProbe)
    offsets = torch.tensor([[[5.0, -3.0]] * 4], requires_grad=True)
    matrix = RetryProbe.get_batch_homography_from_corners_offset(128, 128, offsets)
    image = torch.linspace(0, 1, 128 * 128).reshape(1, 1, 128, 128)
    expected = torch.zeros_like(image)
    expected[..., 3:, :-5] = image[..., :-3, 5:]
    result = RetryProbe.get_batch_warped_image_from_homography(image, matrix)
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=0)
    result.square().mean().backward()
    assert offsets.grad is not None and torch.isfinite(offsets.grad).all()
