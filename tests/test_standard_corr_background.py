import torch
import pytest

from masknmf.demixing.signal_demixer import _compute_standard_correlation_image


def _setup(seed=0, dtype=torch.float32, orthonormal=True):
    g = torch.Generator().manual_seed(seed)
    H, W, R, T, r, K = 30, 40, 50, 1500, 6, 7
    P = H * W
    u = torch.rand(P, R, generator=g, dtype=dtype) * (torch.rand(P, R, generator=g) < 0.08)
    v = torch.randn(R, T, generator=g, dtype=dtype) + 2.0
    if orthonormal:  # like v_bkgd from the SVD
        f2 = torch.linalg.svd(torch.randn(T, r, generator=g, dtype=dtype) + 0.3, full_matrices=False)[0].T.contiguous()
    else:
        f2 = torch.randn(r, T, generator=g, dtype=dtype) + 0.5
    f1 = 15.0 * torch.randn(R, r, generator=g, dtype=dtype)  # background >> residual, as in 1p
    c = torch.rand(T, K, generator=g, dtype=dtype)
    sigma = 0.25
    img = _compute_standard_correlation_image(u.to_sparse_csr(), v, c, (H, W),
                                              noise_std=torch.full((H, W), sigma, dtype=dtype))
    return img, u, v, f1, f2, c, sigma, (H, W)


def _brute(u, v, f1, f2, c, sigma, fov):
    u, v, c = u.double(), v.double(), c.double()
    movie = u @ v if f1 is None else u @ (v - f1.double() @ f2.double())
    T = v.shape[1]
    centered = movie - movie.mean(dim=1, keepdim=True)
    norm = torch.sqrt(centered.square().sum(dim=1) + T * sigma ** 2)
    c_t = c - c.mean(dim=0, keepdim=True)
    c_t = c_t / c_t.norm(dim=0, keepdim=True)
    corr = (centered @ c_t) / norm[:, None]
    return movie.mean(dim=1), norm, corr.T.reshape(-1, *fov)


@pytest.mark.parametrize("orthonormal", [True, False])
def test_background_matches_brute_force(orthonormal):
    img, u, v, f1, f2, c, sigma, fov = _setup(orthonormal=orthonormal)
    img.pixel_batch_size = 97  # force several uneven batches
    img.background = (f1, f2)
    m_ref, n_ref, corr_ref = _brute(u, v, f1, f2, c, sigma, fov)
    assert torch.allclose(img.standard_correlation_image_mean.double(), m_ref, rtol=1e-4, atol=1e-4)
    assert torch.allclose(img.standard_correlation_image_normalizer.double(), n_ref, rtol=1e-4)
    assert (img[:].double() - corr_ref).abs().max() < 1e-4
    assert (img[2:5, 3:20, 7:33].double() - corr_ref[2:5, 3:20, 7:33]).abs().max() < 1e-4  # cropped path


def test_precomputed_v_f2t_and_reset():
    img, u, v, f1, f2, c, sigma, fov = _setup()
    base = img[:].clone()
    img.background = (f1, f2, v @ f2.T)
    _, _, corr_ref = _brute(u, v, f1, f2, c, sigma, fov)
    assert (img[:].double() - corr_ref).abs().max() < 1e-4
    img.background = None
    assert torch.equal(img[:], base)
    _, _, corr_raw = _brute(u, v, None, None, c, sigma, fov)
    assert (img[:].double() - corr_raw).abs().max() < 1e-4


def test_trace_update_keeps_background():
    img, u, v, f1, f2, c, sigma, fov = _setup()
    img.background = (f1, f2)
    c2 = torch.rand_like(c[:, :3])
    img.temporal_demixed = c2  # cheap update, background stays in effect
    _, _, corr_ref = _brute(u, v, f1, f2, c2, sigma, fov)
    assert (img[:].double() - corr_ref).abs().max() < 1e-4


def test_shape_validation():
    img, u, v, f1, f2, *_ = _setup()
    with pytest.raises(ValueError):
        img.background = (f1.T, f2)
