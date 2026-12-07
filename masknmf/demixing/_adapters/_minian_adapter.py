"""
minian results as a masknmf results object. minian (Dong et al. 2022, eLife 11:e70661) saves each variable with
``save_minian`` as its own xarray store in one folder: ``A.zarr`` (unit_id, height, width), ``C.zarr``, ``YrA.zarr``,
``b0.zarr`` and ``c0.zarr`` (unit_id, frame), ``b.zarr`` (height, width) and ``f.zarr`` (frame), each array under the
store's own name with its dimensions in ``_ARRAY_DIMENSIONS``.

minian fits the movie after its own preprocessing (notebooks/pipeline/pipeline.ipynb), which it does not save:
    y = tophat(median(q - min_t q))        q = the movie as 8-bit frames
with a median filter of ``ksize`` pixels and a morphological tophat with a disk of radius ``wnd``. Its model is
    y = A (C + b0 + c0) + b f + residual
where b0 is each unit's baseline and c0 its initial decay. Given the movie minian read, both are recomputed here frame
by frame. With M = median(q - min_t q), so that y = M - opening(M), the residual with respect to the movie counts what
the minimum and the tophat's opening removed as background and leaves what the median filter removed in the residual
(the paper's ``minian_results.py``):
    residual   = y - A (C + b0 + c0) - b f + (movie - min_t q - M)
    background = min_t q + opening(M) + b f + A (b0 + c0) - its per-pixel mean
so movie = A C + background + residual + that mean. The folder holds no frame rate.
"""
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from masknmf.arrays.array_interfaces import ArrayLike
from masknmf.demixing._base_results import BaseResults, frames_as_numpy
from masknmf.demixing._adapters._caiman_adapter import _ChunkedFrames, sample_mean_frame
from masknmf.demixing.demixing_arrays import SignalsArray
from masknmf.demixing.demixing_utils import scipy_sparse_to_torch
from masknmf.utils import SparseCOOTensor

NAMES_REQUIRED = ("A", "C")
# the settings of minian's pipeline notebook, which every minian run starts from; the folder does not record them
KSIZE_MEDIAN_DEFAULT = 7
WND_TOPHAT_DEFAULT = 15


def read_minian_variable(dir_minian: Path, name: str, dims: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Reads ``<dir_minian>/<name>.zarr`` with its axes in the order of ``dims``.

    Args:
        dir_minian (Path): the folder ``save_minian`` wrote
        name (str): the variable, e.g. "C"
        dims (tuple[str, ...]): the order of axes to return

    Returns:
        tuple[np.ndarray, np.ndarray | None]: the array as float32, and its unit ids (None without a unit axis)
    """
    import zarr

    store = zarr.open_group(str(dir_minian / f"{name}.zarr"), mode="r")
    dims_saved = tuple(store[name].attrs["_ARRAY_DIMENSIONS"])
    if set(dims_saved) != set(dims):
        raise ValueError(f"{dir_minian / (name + '.zarr')} has dimensions {dims_saved}, not {dims}")
    values = np.transpose(np.asarray(store[name][:], dtype=np.float32), [dims_saved.index(dim) for dim in dims])
    unit_ids = np.asarray(store["unit_id"][:]) if "unit_id" in dims else None
    return np.ascontiguousarray(values), unit_ids


def read_minian_footprints(dir_minian: Path, unit_ids: np.ndarray, num_units_block: int = 64) -> tuple[sp.csc_matrix, tuple[int, int]]:
    """
    Reads ``A.zarr`` a block of units at a time into a sparse matrix, so the dense (units, height, width) array is
    never held whole.

    Returns:
        tuple[sp.csc_matrix, tuple[int, int]]: (pixels, units) footprints of ``unit_ids``, pixel row * width + col,
        and the (height, width) of the field
    """
    import zarr

    store = zarr.open_group(str(dir_minian / "A.zarr"), mode="r")
    dims_saved = tuple(store["A"].attrs["_ARRAY_DIMENSIONS"])
    if set(dims_saved) != {"unit_id", "height", "width"}:
        raise ValueError(f"{dir_minian / 'A.zarr'} has dimensions {dims_saved}")
    for dim in ("height", "width"):
        coords = np.asarray(store[dim][:])
        if not np.array_equal(coords, np.arange(coords.size)):
            raise ValueError(f"A.zarr's {dim} runs {coords[0]}..{coords[-1]}; cropped minian runs are not supported")
    ## NOTE: A keeps every unit of the last spatial update; C holds the units that survived the temporal update
    positions = unit_positions(np.asarray(store["unit_id"][:]), unit_ids, "A")
    blocks = []
    for start in range(0, positions.size, num_units_block):
        selection = tuple(positions[start:start + num_units_block] if dim == "unit_id" else slice(None) for dim in dims_saved)
        block = store["A"].get_orthogonal_selection(selection)
        block = np.transpose(np.asarray(block, np.float32), [dims_saved.index(d) for d in ("unit_id", "height", "width")])
        blocks.append(sp.csr_matrix(block.reshape(block.shape[0], -1)))
    _, height, width = (store["A"].shape[dims_saved.index(d)] for d in ("unit_id", "height", "width"))
    return sp.csc_matrix(sp.vstack(blocks).T), (height, width)


def unit_positions(unit_ids_saved: np.ndarray, unit_ids: np.ndarray, name: str) -> np.ndarray:
    """Where each of unit_ids sits in unit_ids_saved."""
    order = np.argsort(unit_ids_saved)
    positions = order[np.searchsorted(unit_ids_saved, unit_ids, sorter=order).clip(max=order.size - 1)]
    if not np.array_equal(unit_ids_saved[positions], unit_ids):
        raise ValueError(f"{name}.zarr lacks units that C.zarr holds")
    return positions


class _MinianModel:
    """
    minian's preprocessing and model, frame by frame, from the movie minian read. Pixels are row * width + col.
    """

    chunk_size = 100

    def __init__(self, movie, A: sp.csc_matrix, C: np.ndarray, baseline: np.ndarray, b: np.ndarray, f: np.ndarray,
                 fov_shape: tuple[int, int], ksize_median: int, wnd_tophat: int):
        """
        Args:
            movie: the movie minian read, (frames, height, width)
            A (sp.csc_matrix): (pixels, units) footprints
            C (np.ndarray): (frames, units) calcium traces
            baseline (np.ndarray): (frames, units), b0 + c0
            b (np.ndarray): (pixels,) background footprint
            f (np.ndarray): (frames,) background trace
        """
        import skimage.morphology

        if tuple(movie.shape) != (C.shape[0], *fov_shape):
            raise ValueError(f"movie is {tuple(movie.shape)}, minian's results are {(C.shape[0], *fov_shape)}")
        self._movie = movie
        self._fov_shape = fov_shape
        self._A_T = sp.csr_matrix(A.T, dtype=np.float32)
        self._C = C
        self._baseline = baseline
        self._b = b
        self._f = f
        self._ksize_median = int(ksize_median)
        self._disk = skimage.morphology.disk(int(wnd_tophat)).astype(np.uint8)
        self._glow = None
        self._background_mean = None

    @property
    def num_frames(self) -> int:
        return self._C.shape[0]

    def frames_8bit(self, frame_ids: np.ndarray) -> np.ndarray:
        """The movie as minian reads it, rounded to 8 bits, (k, height, width)."""
        return np.clip(np.rint(frames_as_numpy(self._movie, frame_ids)), 0, 255).astype(np.uint8)

    @property
    def glow(self) -> np.ndarray:
        """Each pixel's minimum over every 8-bit frame, which minian subtracts first; one pass over the movie, kept."""
        if self._glow is None:
            glow = np.full(self._fov_shape, 255, np.uint8)
            for start in range(0, self.num_frames, self.chunk_size):
                frames = self.frames_8bit(np.arange(start, min(start + self.chunk_size, self.num_frames)))
                glow = np.minimum(glow, frames.min(axis=0))
            self._glow = glow
        return self._glow

    def _filter(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        filtered = cv2.medianBlur(frame, self._ksize_median)
        return filtered, cv2.morphologyEx(filtered, cv2.MORPH_TOPHAT, self._disk)

    def preprocessed(self, frames_8bit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """minian's ``denoise`` (median, M) then ``remove_background`` (tophat, y) of 8-bit frames, each float32."""
        from concurrent.futures import ThreadPoolExecutor

        ## NOTE: minian keeps uint8 through both filters; q - glow cannot wrap since glow is the minimum
        glowless = frames_8bit - self.glow[None]
        # cv2 releases the GIL: threads over frames run 7x faster than one at a time (600 x 600, 11 ms a frame alone)
        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
            filtered = list(pool.map(self._filter, glowless))
        return np.stack([m for m, _ in filtered]).astype(np.float32), np.stack([y for _, y in filtered]).astype(np.float32)

    def _background_full(self, frame_ids: np.ndarray) -> np.ndarray:
        return self._split_full(frame_ids)["background"]

    @property
    def background_mean(self) -> np.ndarray:
        """The background before its mean is removed, averaged over evenly spaced frames, (height, width); kept."""
        if self._background_mean is None:
            self._background_mean = sample_mean_frame(self._background_full, self.num_frames)
        return self._background_mean

    def split(self, frame_ids: np.ndarray) -> dict[str, np.ndarray]:
        """The movie, its mean-zero background and residual at frame_ids, each (k, height, width)."""
        parts = self._split_full(frame_ids)
        return {"movie": parts["movie"], "background": parts["background"] - self.background_mean, "residual": parts["residual"]}

    def _split_full(self, frame_ids: np.ndarray) -> dict[str, np.ndarray]:
        movie = frames_as_numpy(self._movie, frame_ids).astype(np.float32)
        frames_8bit = np.clip(np.rint(movie), 0, 255).astype(np.uint8)
        filtered, y = self.preprocessed(frames_8bit)
        k = len(frame_ids)
        shape = (k, *self._fov_shape)
        background_model = (self._f[frame_ids, None] * self._b[None]).reshape(shape)
        units = ((self._C[frame_ids] + self._baseline[frame_ids]) @ self._A_T).reshape(shape)
        baseline_units = (self._baseline[frame_ids] @ self._A_T).reshape(shape)
        removed = self.glow[None].astype(np.float32) + filtered - y  ## min_t q + opening(M)
        residual = y - units - background_model + (movie - self.glow[None] - filtered)
        return {"movie": movie, "background": removed + background_model + baseline_units, "residual": residual}


class MinianBackgroundArray(_ChunkedFrames):
    """min_t q + opening(M) + b f + A (b0 + c0), less its per-pixel mean (see the module docstring)."""

    def __init__(self, model: _MinianModel):
        self._model = model

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._model.num_frames, *self._model._fov_shape)

    def _frames(self, frame_ids):
        return self._model.split(frame_ids)["background"]


class MinianResidualArray(_ChunkedFrames):
    """minian's residual with respect to the movie: y - A (C + b0 + c0) - b f plus what the median filter removed."""

    def __init__(self, model: _MinianModel):
        self._model = model

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._model.num_frames, *self._model._fov_shape)

    def _frames(self, frame_ids):
        return self._model.split(frame_ids)["residual"]


class MinianResults(BaseResults):

    pipeline = "minian"
    source = "a minian folder (A.zarr, C.zarr) or one of its stores"
    fits_raw = True

    @classmethod
    def expand(cls, path: Path) -> list[Path]:
        """The folder ``save_minian`` wrote, from the folder itself or one of its stores."""
        path = Path(path).expanduser()
        if path.suffix == ".zarr":
            path = path.parent
        return [path] if all((path / f"{name}.zarr" / name).is_dir() for name in NAMES_REQUIRED) else []

    @classmethod
    def matches(cls, path: Path) -> bool:
        return len(cls.expand(path)) > 0

    @classmethod
    def describe(cls, path: Path) -> str:
        import zarr

        dir_minian = cls.expand(path)[0]
        store = zarr.open_group(str(dir_minian / "C.zarr"), mode="r")
        sizes = dict(zip(store["C"].attrs["_ARRAY_DIMENSIONS"], store["C"].shape))
        return f"minian: {sizes['unit_id']} units, {sizes['frame']} frames"

    @classmethod
    def from_path(cls, path: Path, raw: ArrayLike | str | Path | None = None, device: str = "cpu") -> tuple["MinianResults", ArrayLike | None, list[str]]:
        """raw is the movie minian read; with it come the background and residual."""
        from masknmf.io import load_movie

        if isinstance(raw, (str, Path)):
            raw = load_movie(raw)
        results = cls(cls.expand(path)[0], device=device)
        skipped = []
        if raw is not None and tuple(raw.shape) != tuple(results.shape):
            skipped.append(f"raw movie shape {tuple(raw.shape)} does not match minian's {tuple(results.shape)}; not used")
            raw = None
        if raw is not None:
            try:
                results = cls(cls.expand(path)[0], device=device, movie=raw)
            except ValueError as e:
                skipped.append(f"{e}; the movie is shown without a background or residual")
        return results, raw, skipped

    def __init__(self, dir_minian: str | os.PathLike, device: str | torch.device = "cpu", movie: ArrayLike | None = None,
                 ksize_median: int = KSIZE_MEDIAN_DEFAULT, wnd_tophat: int = WND_TOPHAT_DEFAULT):
        """
        Args:
            dir_minian (str | os.PathLike): the folder ``save_minian`` wrote
            device (str | torch.device): where the footprints and traces live
            movie (ArrayLike | None): the movie minian read, (frames, height, width); gives the background and residual
            ksize_median (int): ``denoise``'s median filter size in the run
            wnd_tophat (int): ``remove_background``'s tophat disk radius in the run
        """
        dir_minian = Path(dir_minian)
        traces, unit_ids = read_minian_variable(dir_minian, "C", ("frame", "unit_id"))
        footprints, (height, width) = read_minian_footprints(dir_minian, unit_ids)
        self._shape = (traces.shape[0], height, width)
        self._unit_ids = unit_ids
        self._footprints = footprints
        self._spatial_demixed = scipy_sparse_to_torch(footprints).coalesce()
        self._temporal_demixed = torch.from_numpy(traces)
        traces_raw = traces
        if (dir_minian / "YrA.zarr" / "YrA").is_dir():
            traces_raw, unit_ids_raw = read_minian_variable(dir_minian, "YrA", ("frame", "unit_id"))
            traces_raw = np.ascontiguousarray(traces_raw[:, unit_positions(unit_ids_raw, unit_ids, "YrA")])
        self._temporal_demixed_raw = torch.from_numpy(traces_raw)
        self._signals_array = SignalsArray.from_tensors((height, width), self._spatial_demixed, self._temporal_demixed)

        self._model = None
        self._roi_averages_cache = None
        if movie is not None:
            names_missing = [name for name in ("b", "f", "b0", "c0") if not (dir_minian / f"{name}.zarr" / name).is_dir()]
            if names_missing:
                raise ValueError(f"a movie was given, but {dir_minian} lacks {', '.join(n + '.zarr' for n in names_missing)}")
            baseline = np.zeros_like(traces)
            for name in ("b0", "c0"):
                values, unit_ids_saved = read_minian_variable(dir_minian, name, ("frame", "unit_id"))
                baseline += values[:, unit_positions(unit_ids_saved, unit_ids, name)]
            b, _ = read_minian_variable(dir_minian, "b", ("height", "width"))
            f, _ = read_minian_variable(dir_minian, "f", ("frame",))
            # minian's compute_trace fills b and f's NaNs with 0
            self._model = _MinianModel(movie, footprints, traces, baseline, np.nan_to_num(b).ravel(), np.nan_to_num(f),
                                       (height, width), ksize_median, wnd_tophat)

        self._device = torch.device("cpu")
        self.to(device)

    def to(self, new_device: str | torch.device):
        updated_device = torch.device(new_device)
        self._spatial_demixed = self._spatial_demixed.to(updated_device)
        self._temporal_demixed = self._temporal_demixed.to(updated_device)
        self._temporal_demixed_raw = self._temporal_demixed_raw.to(updated_device)
        self._signals_array.to(updated_device)
        self._device = updated_device

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def unit_ids(self) -> np.ndarray:
        """(units,), minian's ``unit_id`` of each column of the footprints and traces."""
        return self._unit_ids

    @property
    def spatial_demixed(self) -> SparseCOOTensor:
        """``A``, (pixels, units), pixel row * width + col."""
        return self._spatial_demixed

    @property
    def temporal_demixed(self) -> torch.Tensor:
        """``C``, (frames, units): the calcium traces minian's temporal update fits."""
        return self._temporal_demixed

    @property
    def temporal_demixed_raw(self) -> torch.Tensor:
        """``YrA``, (frames, units): the movie projected on each footprint with the other units removed; ``C`` when it was not saved."""
        return self._temporal_demixed_raw

    @property
    def signals_array(self) -> SignalsArray:
        return self._signals_array

    @property
    def fluctuating_background_array(self) -> MinianBackgroundArray | None:
        """None without the movie minian read."""
        return None if self._model is None else MinianBackgroundArray(self._model)

    @property
    def raw_residual_array(self) -> MinianResidualArray | None:
        """None without the movie minian read."""
        return None if self._model is None else MinianResidualArray(self._model)

    def _compute_roi_averages(self) -> dict[str, np.ndarray]:
        """Each unit's footprint-weighted average (weights sum to one) of the background and residual, (units, frames)."""
        if self._roi_averages_cache is None:
            weights = sp.csr_matrix((self._footprints @ sp.diags(1.0 / np.maximum(np.asarray(self._footprints.sum(axis=0)).ravel(), 1e-12))).T)
            averages = {name: np.zeros((weights.shape[0], self._shape[0]), np.float32) for name in ("background", "residual")}
            for start in range(0, self._shape[0], self._model.chunk_size):
                ids = np.arange(start, min(start + self._model.chunk_size, self._shape[0]))
                parts = self._model.split(ids)
                for name in averages:
                    averages[name][:, ids] = weights @ parts[name].reshape(len(ids), -1).T
            self._roi_averages_cache = averages
        return self._roi_averages_cache

    @property
    def fluctuating_background_roi_averages(self) -> torch.Tensor | None:
        if self._model is None:
            return None
        return torch.from_numpy(self._compute_roi_averages()["background"]).to(self._device)

    @property
    def residual_roi_averages(self) -> torch.Tensor | None:
        if self._model is None:
            return None
        return torch.from_numpy(self._compute_roi_averages()["residual"]).to(self._device)
