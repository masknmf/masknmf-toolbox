"""The comparison viewer pairs signals by the masknmf paper's rules (masknmf-paper-analyses dev/scripts) and finds the pieces of a split."""

import numpy as np
import scipy.optimize
import torch

from masknmf.visualization.multiresult_vis import (
    compute_spike_band, find_pieces, footprint_cosine, match_centroids, match_components, match_footprints,
)

HEIGHT, WIDTH = 20, 24


def paper_match_components(cosine, band_a, band_b, min_cosine=0.5, min_correlation=0.5):
    """voltage_comparison.match_components at masknmf-paper-analyses 4088523, copied."""
    allowed = np.where(cosine >= min_cosine, cosine, 0.0)
    index_a, index_b = scipy.optimize.linear_sum_assignment(allowed, maximize=True)
    keep = allowed[index_a, index_b] > 0
    index_a, index_b = index_a[keep], index_b[keep]
    standardized_a = (band_a[:, index_a] - band_a[:, index_a].mean(0)) / band_a[:, index_a].std(0)
    standardized_b = (band_b[:, index_b] - band_b[:, index_b].mean(0)) / band_b[:, index_b].std(0)
    correlation = (standardized_a * standardized_b).mean(0)
    keep = correlation >= min_correlation
    return index_a[keep], index_b[keep], correlation[keep], int(index_a.size)


def to_sparse(footprints: np.ndarray) -> torch.Tensor:
    """(signals, height, width) -> sparse (pixels, signals), pixel = row * width + col."""
    return torch.from_numpy(footprints.reshape(len(footprints), -1).T.copy()).to_sparse_coo()


def square(row: int, col: int, half: int = 2) -> np.ndarray:
    image = np.zeros((HEIGHT, WIDTH), np.float32)
    image[row - half : row + half + 1, col - half : col + half + 1] = 1.0
    return image


def test_trace_checked_pairs_equal_the_papers_match_components():
    rng = np.random.default_rng(0)
    cosine = rng.random((12, 15))
    traces_a, traces_b = rng.standard_normal((300, 12)), rng.standard_normal((300, 15))
    traces_b[:, :12] += 2.0 * traces_a[:, rng.permutation(12)]
    ours, theirs = match_components(cosine, traces_a, traces_b), paper_match_components(cosine, traces_a, traces_b)
    for mine, paper in zip(ours, theirs):
        np.testing.assert_array_equal(mine, paper)


def test_the_footprint_rule_assigns_on_the_unthresholded_cosine_like_the_papers_giant_pairing():
    ## the unthresholded assignment takes the diagonal (0.6 + 0.45), the thresholded one 0.7 alone
    cosine = np.array([[0.6, 0.7], [0.0, 0.45]])
    rows, cols = match_footprints(cosine, 0.5)
    assert rows.tolist() == [0] and cols.tolist() == [0]
    traces = np.arange(6.0).reshape(3, 2)  ## every pair correlates perfectly
    rows, cols, _, _ = match_components(cosine, traces, traces)
    assert rows.tolist() == [0] and cols.tolist() == [1]


def test_centroids_pair_within_4_px_one_to_one():
    a = np.stack([square(5, 5), square(14, 16)])
    b = np.stack([square(8, 5), square(14, 21), square(5, 6)])  ## 3 px off, 5 px off, 1 px off
    rows, cols = match_centroids(to_sparse(a), to_sparse(b), width=WIDTH)
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 2)]


def test_a_split_source_shows_as_its_pair_and_its_unpaired_pieces():
    host = square(10, 10, half=4)
    left, right = host.copy(), host.copy()
    left[:, 10:], right[:, :11] = 0.0, 0.0
    other = square(3, 20, half=1)
    a = np.stack([host, square(3, 3)])
    b = np.stack([right, other, left])
    cosine = footprint_cosine(to_sparse(a), to_sparse(b))
    match_a, match_b = np.array([2, -1]), np.array([-1, -1, 0])
    pieces, host_b = find_pieces(cosine, match_a, match_b)
    assert pieces == [[2, 0], []] and host_b.tolist() == [0, -1, 0]


def test_the_spike_band_removes_a_25_frame_running_median():
    traces = np.cumsum(np.random.default_rng(1).standard_normal((200, 3)), axis=0)
    band = compute_spike_band(traces)
    i = 100
    np.testing.assert_allclose(band[i], traces[i] - np.median(traces[i - 12 : i + 13], axis=0))
