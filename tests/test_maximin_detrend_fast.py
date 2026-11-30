"""The fast rolling min/max and fused trend subtraction give the same results as the max_pool1d implementation."""
import pytest
import torch

from masknmf.compression.preprocessing import (MaximinSplineDetrend, _point_reflect_pad, rolling_max_doubling,
                                               rolling_min_doubling)

F = torch.nn.functional


def _reference_forward(det, data):
    """MaximinSplineDetrend.forward as it was before the rolling-max change (max_pool1d, separate subtraction)."""
    x = data.t().unsqueeze(1)
    if det.edge_mode == "line":
        padded = _point_reflect_pad(x, 2 * det.window_padding + det.gaussian_padding,
                                    anchor_frames=max(2, det.window_padding))
        smoothed = F.conv1d(padded, det.gaussian_kernel)
        traces_min = -F.max_pool1d(-smoothed, kernel_size=det.window, stride=1)
        traces_max_min = F.max_pool1d(traces_min, kernel_size=det.window, stride=1)
    else:
        smoothed = F.conv1d(F.pad(x, (det.gaussian_padding, det.gaussian_padding), mode="reflect"), det.gaussian_kernel)
        traces_min = -F.max_pool1d(F.pad(-smoothed, (det.window_padding, det.window_padding), mode="reflect"),
                                   kernel_size=det.window, stride=1)
        traces_max_min = F.max_pool1d(F.pad(traces_min, (det.window_padding, det.window_padding), mode="reflect"),
                                      kernel_size=det.window, stride=1)
    baseline = traces_max_min.squeeze(1).t()
    coeffs = det.solve_matrix @ baseline
    return data - det.basis @ coeffs, coeffs


@pytest.mark.parametrize("n,length,window", [(7, 50, 3), (7, 50, 7), (5, 101, 33), (3, 451, 451), (11, 1000, 451),
                                             (6, 40, 1), (3, 64, 64), (3, 65, 64)])
def test_rolling_extrema_match_max_pool(n, length, window):
    torch.manual_seed(0)
    x = torch.randn(n, 1, length)
    assert torch.equal(rolling_max_doubling(x, window), F.max_pool1d(x, kernel_size=window, stride=1))
    assert torch.equal(rolling_min_doubling(x, window), -F.max_pool1d(-x, kernel_size=window, stride=1))


def test_rolling_extrema_with_ties():
    x = torch.randint(-3, 3, (9, 1, 777)).float()
    assert torch.equal(rolling_max_doubling(x, 151), F.max_pool1d(x, 151, stride=1))
    assert torch.equal(rolling_min_doubling(x, 151), -F.max_pool1d(-x, 151, stride=1))


@pytest.mark.parametrize("edge_mode", ["line", "mirror"])
def test_detrender_matches_reference(edge_mode):
    torch.manual_seed(0)
    num_frames, num_pixels = 4000, 60
    data = torch.cumsum(torch.randn(num_frames, num_pixels), 0) * 0.05 + torch.randn(num_frames, num_pixels)
    det = MaximinSplineDetrend(num_frames=num_frames, num_knots=12, window=451, sigma=9.0, edge_mode=edge_mode)
    detrended, coeffs = det(data)
    ref_detrended, ref_coeffs = _reference_forward(det, data)
    assert detrended.shape == data.shape
    assert torch.equal(coeffs, ref_coeffs)
    assert torch.allclose(detrended, ref_detrended, rtol=0, atol=1e-5)   # addmm may round differently on GPU


@pytest.mark.parametrize("edge_mode", ["line", "mirror"])
def test_detrender_keeps_memory_layout(edge_mode):
    """A transposed (pixels, frames) tile comes back with each pixel's frames contiguous, as data - trend did."""
    torch.manual_seed(0)
    num_frames, num_pixels = 3000, 40
    tile = torch.randn(num_pixels, num_frames)          # (pixels, frames), as in get_local_correlation_structure
    det = MaximinSplineDetrend(num_frames=num_frames, num_knots=10, window=301, sigma=9.0, edge_mode=edge_mode)
    detrended, coeffs = det(tile.T)
    assert detrended.T.is_contiguous()
    ref_detrended, ref_coeffs = _reference_forward(det, tile.T)
    assert torch.equal(coeffs, ref_coeffs)
    assert torch.allclose(detrended, ref_detrended, rtol=0, atol=1e-5)
    plain, _ = det(tile.T.contiguous())                 # an ordinary (frames, pixels) tensor stays row-major
    assert plain.is_contiguous()
