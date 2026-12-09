"""Other pipelines' background and residual split the movie they demixed exactly, and results of another shape are placed on a target's frames and pixels."""

import h5py
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from masknmf.demixing._adapters import Alignment, AlignedResults, GiantResults, MinianResults, adapter_for, estimate_alignment
from masknmf.demixing._adapters._giant_adapter import bspline_basis

from test_adapter_sources import FRAMES, GIANT_ACTIVITY_CHANNEL, GIANT_CHANNELS, GIANT_SOURCES, HEIGHT, WIDTH, write_giant_matlab_run

MINIAN_UNITS = ((5, 6), (10, 14), (11, 15))  ## the last two overlap


def write_minian_variable(folder, name: str, values: np.ndarray, dims: tuple[str, ...], unit_ids=None) -> None:
    """One store as minian's save_minian writes it: the array under its own name, its dimensions in _ARRAY_DIMENSIONS."""
    import zarr

    store = zarr.open_group(str(folder / f"{name}.zarr"), mode="w", zarr_format=2)
    store.create_array(name, data=values).attrs["_ARRAY_DIMENSIONS"] = list(dims)
    sizes = dict(zip(dims, values.shape))
    for dim in dims:
        coords = unit_ids if dim == "unit_id" else np.arange(sizes[dim])
        store.create_array(dim, data=np.asarray(coords)).attrs["_ARRAY_DIMENSIONS"] = [dim]


def minian_footprints() -> np.ndarray:
    """(units, height, width), a 5 x 5 Gaussian at each of MINIAN_UNITS."""
    rows, cols = np.mgrid[:HEIGHT, :WIDTH]
    return np.stack([np.exp(-((rows - r0) ** 2 + (cols - c0) ** 2) / 3.0) * ((np.abs(rows - r0) <= 2) & (np.abs(cols - c0) <= 2))
                     for r0, c0 in MINIAN_UNITS]).astype(np.float32)


@pytest.fixture
def minian_folder(tmp_path):
    """A minian folder whose A keeps a unit C dropped, in another unit order, and the movie minian read."""
    pytest.importorskip("zarr")
    rng = np.random.default_rng(7)
    folder = tmp_path / "minian"
    unit_ids = np.array([3, 8, 11])
    footprints = minian_footprints()
    write_minian_variable(folder, "A", np.concatenate([footprints[::-1], footprints[:1] * 0.5]), ("unit_id", "height", "width"), np.array([11, 8, 3, 20]))
    for name in ("C", "YrA", "b0", "c0"):
        write_minian_variable(folder, name, rng.random((3, FRAMES)).astype(np.float32), ("unit_id", "frame"), unit_ids)
    write_minian_variable(folder, "b", rng.random((HEIGHT, WIDTH)).astype(np.float32), ("height", "width"))
    write_minian_variable(folder, "f", rng.random(FRAMES).astype(np.float32), ("frame",))
    movie = (40 + 150 * rng.random((FRAMES, HEIGHT, WIDTH))).astype(np.float32)
    return folder, movie


def test_a_minian_folder_opens_with_its_units_matched_by_id(minian_folder):
    folder, _ = minian_folder
    assert adapter_for(folder) is MinianResults and adapter_for(folder / "C.zarr") is MinianResults
    results = MinianResults(folder)
    footprints = results.spatial_demixed.to_dense().numpy().T.reshape(3, HEIGHT, WIDTH)
    assert np.allclose(footprints, minian_footprints()) and results.shape == (FRAMES, HEIGHT, WIDTH)
    assert results.raw_residual_array is None and results.fluctuating_background_array is None


def test_minians_residual_is_its_preprocessed_movie_less_its_model_plus_what_the_median_filter_removed(minian_folder):
    import cv2
    import skimage.morphology
    import zarr

    folder, movie = minian_folder
    results, raw, skipped = MinianResults.from_path(folder, raw=movie)
    assert raw is movie and skipped == []
    read = {name: np.asarray(zarr.open_group(str(folder / f"{name}.zarr"))[name][:]) for name in ("C", "b0", "c0", "b", "f")}
    frames_8bit = np.clip(np.rint(movie), 0, 255).astype(np.uint8)
    glow = frames_8bit.min(axis=0)
    filtered = np.stack([cv2.medianBlur(frame, 7) for frame in frames_8bit - glow])
    preprocessed = np.stack([cv2.morphologyEx(frame, cv2.MORPH_TOPHAT, skimage.morphology.disk(15)) for frame in filtered]).astype(np.float32)
    units = np.einsum("uf,uhw->fhw", read["C"] + read["b0"] + read["c0"], minian_footprints())
    ## the paper's minian_results.compute_residual(is_raw=True)
    expected = preprocessed - units - read["f"][:, None, None] * read["b"][None] + (movie - glow - filtered.astype(np.float32))
    residual = results.raw_residual_array[:]
    background = results.fluctuating_background_array[:]
    assert np.allclose(residual, expected, atol=1e-4)
    assert np.allclose(background.mean(axis=0), 0, atol=1e-3)
    signals = results.signals_array[:]
    signals = signals.numpy() if isinstance(signals, torch.Tensor) else signals
    assert np.allclose(signals + background + results._model.background_mean + residual, movie, atol=1e-3)
    averages = results.residual_roi_averages.numpy()
    weights = minian_footprints().reshape(3, -1)
    assert np.allclose(averages, (weights / weights.sum(1, keepdims=True)) @ residual.reshape(FRAMES, -1).T, atol=1e-4)


def add_giant_baseline(folder, f0: np.ndarray, baseline_window: float) -> None:
    """Adds F0 (frames, sources) of the activity channel and the baseline window to write_giant_matlab_run's summary, as h5py reads MATLAB's (sources, channels, frames)."""
    f0_channels = np.full((f0.shape[0], GIANT_CHANNELS, f0.shape[1]), np.nan, np.float32)
    f0_channels[:, GIANT_ACTIVITY_CHANNEL - 1] = f0
    with h5py.File(folder / "source_extraction" / "experiment_summary.h5", "a") as f:
        f["Path1/sources/temporal/F0"] = f0_channels
        f["params/baselineWindow_samps"] = np.full((1, 1), baseline_window)


def test_a_giant_matlab_runs_background_and_its_mean_reproduce_its_f0_and_its_residual_uses_the_least_squares_traces(tmp_path):
    folder = tmp_path / "giant_matlab"
    write_giant_matlab_run(folder)
    rng = np.random.default_rng(8)
    f0 = (5 + rng.random((FRAMES, len(GIANT_SOURCES)))).astype(np.float32)
    add_giant_baseline(folder, f0, baseline_window=20.0)
    results = GiantResults(folder)
    background = results.fluctuating_background_array[:]
    assert np.allclose(background.mean(axis=0), 0, atol=1e-3)
    footprints = results.spatial_demixed.to_dense().numpy()
    projected = (background + results.baseline.mean_frame).reshape(FRAMES, -1) @ footprints / (footprints ** 2).sum(axis=0)
    assert np.allclose(projected, f0, rtol=1e-4)  ## the background is float32 at ~400 here
    signals_raw = results.temporal_demixed_raw.numpy() @ footprints.T  ## (frames, pixels)
    expected = results.registered_array[:] - signals_raw.reshape(results.shape) - background - results.baseline.mean_frame
    assert np.allclose(results.raw_residual_array[:], expected, atol=1e-3, equal_nan=True)


def test_a_giant_run_without_f0_in_movie_units_has_no_residual(tmp_path):
    folder = tmp_path / "giant_matlab"
    write_giant_matlab_run(folder)
    results = GiantResults(folder)
    assert results.raw_residual_array is None and results.fluctuating_background_roi_averages is None


def test_giants_baseline_splines_tile_the_trial_as_its_bspline_basis():
    basis = bspline_basis(num_frames=101, knot_spacing=20.0)
    assert basis.shape == (101, 5 + 3) and np.allclose(basis.sum(axis=1), 1.0)


@pytest.fixture
def two_placements():
    """A textured movie and the same recording 3 frames later, 2 rows down, 1 column left, on a canvas 4 px larger."""
    rng = np.random.default_rng(9)
    scene = rng.random((60, 30, 36)).astype(np.float32) + np.linspace(0, 3, 60)[:, None, None] * rng.random((60, 1, 1)).astype(np.float32)
    target = scene[3:53, 4:24, 6:30]
    source = scene[:47, 2:26, 7:35]  ## target[t, y, x] = source[t + 3, y + 2, x - 1]
    return target, source


def test_the_frame_and_pixel_offsets_of_two_placements_are_found(two_placements):
    target, source = two_placements
    alignment = estimate_alignment(target, source, max_frame_offset=10, max_pixel_offset=5)
    assert (alignment.frame_offset, alignment.row_offset, alignment.col_offset) == (-3, 2, -1)
    assert alignment.frame_correlation > 0.99 and alignment.image_correlation > 0.9


class _ToyResults:
    """Footprints, traces and a registered movie, as an adapter exposes them."""

    pipeline = "toy"
    frame_rate = 10.0
    shifts = None
    temporal_demixed_raw = None

    def __init__(self, registered: np.ndarray, footprints: np.ndarray, traces: np.ndarray):
        self.registered_array = registered
        self.shape = registered.shape
        self.spatial_demixed = torch.from_numpy(footprints.reshape(len(footprints), -1).T.copy()).to_sparse_coo()
        self.temporal_demixed = torch.from_numpy(traces)


def test_aligned_results_carry_footprints_traces_and_movies_onto_the_target(two_placements):
    target, source = two_placements
    footprints = np.zeros((2, *source.shape[1:]), np.float32)
    footprints[0, 5:8, 9:12] = 1.0
    footprints[1, 0, 0] = 1.0  ## off the target: row 0 - 2 < 0
    traces = np.random.default_rng(1).random((source.shape[0], 2)).astype(np.float32)
    aligned = AlignedResults(_ToyResults(source, footprints, traces), target.shape, Alignment(-3, 2, -1))
    assert aligned.source_ids.tolist() == [0]
    placed = aligned.spatial_demixed.to_dense().numpy()[:, 0].reshape(target.shape[1:])
    assert np.array_equal(np.argwhere(placed > 0).min(0), [5 - 2, 9 + 1])
    ## target frames 44.. and column 0 lie past the source's last frame and left edge
    assert np.allclose(aligned.temporal_demixed[:44, 0].numpy(), traces[3:, 0]) and not aligned.temporal_demixed[44:].any()
    registered = aligned.registered_array[:]
    assert np.allclose(registered[:44, :, 1:], target[:44, :, 1:])
    assert np.isnan(registered[44:]).all() and np.isnan(registered[:, :, 0]).all()


def test_caimans_background_is_mean_zero_and_its_residual_is_the_movie_less_every_component_and_the_ring_model(tmp_path):
    from masknmf.demixing._adapters import CaimanResults
    from masknmf.demixing._adapters._caiman_adapter import caiman_f_to_c_pixel_order

    from test_adapter_sources import write_caiman_file

    path = tmp_path / "cnmfe.hdf5"
    write_caiman_file(path, with_ring_model=True)
    rng = np.random.default_rng(10)
    pixels = HEIGHT * WIDTH
    W = sp.random(pixels, pixels, density=0.02, random_state=11, dtype=np.float32, format="csc")
    b0 = (50 + 10 * rng.random(pixels)).astype(np.float32)
    with h5py.File(path, "a") as f:
        del f["estimates/W"], f["estimates/b0"]
        group = f["estimates"].create_group("W")
        group["data"], group["indices"], group["indptr"], group["shape"] = W.data, W.indices, W.indptr, np.array(W.shape)
        f["estimates/b0"] = b0
        A_f = sp.csc_matrix((f["estimates/A/data"][:], f["estimates/A/indices"][:], f["estimates/A/indptr"][:]), tuple(f["estimates/A/shape"][:]))
        C = f["estimates/C"][:]
    movie = (40 + 150 * rng.random((FRAMES, HEIGHT, WIDTH))).astype(np.float32)
    results, _, skipped = CaimanResults.from_path(path, raw=movie)
    assert skipped == []
    Y = movie.transpose(2, 1, 0).reshape(pixels, FRAMES)  ## caiman's Fortran pixel order
    B = b0[:, None] + W @ (Y - A_f @ C - b0[:, None])
    B = B.reshape(WIDTH, HEIGHT, FRAMES).transpose(2, 1, 0)
    background, residual = results.fluctuating_background_array[:], results.raw_residual_array[:]
    assert np.allclose(background, B - B.mean(axis=0), atol=1e-3)
    rejected = (caiman_f_to_c_pixel_order(A_f[:, [1]], (HEIGHT, WIDTH)) @ C[[1]]).T.reshape(FRAMES, HEIGHT, WIDTH)
    signals = results.signals_array[:]
    signals = signals.numpy() if isinstance(signals, torch.Tensor) else signals
    assert np.allclose(residual, movie - signals - rejected - B, atol=1e-3)
    weights = results.spatial_demixed.to_dense().numpy().T
    weights = weights / weights.sum(axis=1, keepdims=True)
    assert np.allclose(results.fluctuating_background_roi_averages.numpy(), weights @ background.reshape(FRAMES, -1).T, atol=1e-3)
    assert np.allclose(results.residual_roi_averages.numpy(), weights @ residual.reshape(FRAMES, -1).T, atol=1e-3)
