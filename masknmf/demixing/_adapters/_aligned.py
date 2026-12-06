"""
Results of one pipeline placed on another's frames and pixels, so two pipelines that cropped, padded or trimmed the
same recording differently can be compared frame by frame and pixel by pixel. GIAnT, for one, registers onto a canvas
a few pixels larger than the scan and starts after the frames masknmf's glutamate pipeline marks bad.

The placement is a whole-frame and whole-pixel offset:
    target[t, y, x] = source[t - frame_offset, y + row_offset, x + col_offset]
Target frames and pixels the source does not cover are NaN in movies and 0 in traces (0, as GIAnT's censored frames,
keeps every trace's peak finite).
"""
from dataclasses import dataclass

import numpy as np
import torch

from masknmf.arrays.array_interfaces import ArrayLike, LazyFrameLoader
from masknmf.demixing._base_results import BaseResults, frames_as_numpy
from masknmf.demixing.demixing_arrays import SignalsArray
from masknmf.utils import SparseCOOTensor


@dataclass(frozen=True)
class Alignment:
    """target[t, y, x] = source[t - frame_offset, y + row_offset, x + col_offset]."""

    frame_offset: int
    row_offset: int
    col_offset: int
    frame_correlation: float = float("nan")  ## of the two movies' per-frame mean brightness at frame_offset
    image_correlation: float = float("nan")  ## of the two mean images at the pixel offset


def frame_means_and_mean_image(movie, chunk_size: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Each frame's mean over its recorded (finite) pixels, (frames,), and the movie's mean image, NaN-aware."""
    num_frames = movie.shape[0]
    means = np.zeros(num_frames)
    total = np.zeros(movie.shape[1:])
    counts = np.zeros(movie.shape[1:])
    for start in range(0, num_frames, chunk_size):
        frames = frames_as_numpy(movie, np.arange(start, min(start + chunk_size, num_frames))).astype(np.float64)
        finite = np.isfinite(frames)
        frames = np.where(finite, frames, 0.0)
        means[start:start + len(frames)] = frames.sum(axis=(1, 2)) / np.maximum(finite.sum(axis=(1, 2)), 1)
        total += frames.sum(axis=0)
        counts += finite.sum(axis=0)
    return means, np.where(counts > 0, total / np.maximum(counts, 1), np.nan)


def best_frame_offset(means_target: np.ndarray, means_source: np.ndarray, max_offset: int) -> tuple[int, float]:
    """
    The frame_offset in [-max_offset, max_offset] that best correlates the frame-to-frame changes of the two mean
    traces, over the frames both cover, with that correlation.
    """
    changes_target, changes_source = np.diff(means_target), np.diff(means_source)
    best = (0, -np.inf)
    for offset in range(-max_offset, max_offset + 1):
        start_target = max(offset, 0)
        stop_target = min(changes_target.size, changes_source.size + offset)
        if stop_target - start_target < 10:
            continue
        a = changes_target[start_target:stop_target]
        b = changes_source[start_target - offset:stop_target - offset]
        correlation = np.corrcoef(a, b)[0, 1]
        if correlation > best[1]:
            best = (offset, float(correlation))
    return best


def best_pixel_offset(image_target: np.ndarray, image_source: np.ndarray, max_offset: int) -> tuple[int, int, float]:
    """
    The (row_offset, col_offset), each within max_offset, at which image_source[y + row, x + col] best correlates
    with image_target[y, x] over the pixels both cover, with that correlation. Each image is high-passed (minus its
    15 px box blur) first, so the overall brightness gradient does not decide the offset.
    """
    import scipy.ndimage

    filtered = []
    for image in (image_target, image_source):
        image = np.nan_to_num(image.astype(np.float64), nan=np.nanmean(image))
        filtered.append(image - scipy.ndimage.uniform_filter(image, size=15))
    target, source = filtered
    best = (0, 0, -np.inf)
    for row in range(-max_offset, max_offset + 1):
        for col in range(-max_offset, max_offset + 1):
            rows = slice(max(0, -row), min(target.shape[0], source.shape[0] - row))
            cols = slice(max(0, -col), min(target.shape[1], source.shape[1] - col))
            a = target[rows, cols]
            b = source[rows.start + row:rows.stop + row, cols.start + col:cols.stop + col]
            if a.size < 0.5 * target.size:
                continue
            correlation = np.corrcoef(a.ravel(), b.ravel())[0, 1]
            if correlation > best[2]:
                best = (row, col, float(correlation))
    return best


def estimate_alignment(movie_target, movie_source, max_frame_offset: int = 500, max_pixel_offset: int = 20) -> Alignment:
    """
    The whole-frame, whole-pixel placement of movie_source on movie_target: the frame offset from the two movies'
    mean brightness over time, then the pixel offset from their mean images over the frames both cover.

    Parameters
    ----------
    movie_target, movie_source
        (frames, height, width) movies of the same recording, e.g. two pipelines' registered movies.
    max_frame_offset : int
        Largest frame offset searched, either way.
    max_pixel_offset : int
        Largest row or column offset searched, either way.
    """
    means_target, _ = frame_means_and_mean_image(movie_target)
    means_source, image_source = frame_means_and_mean_image(movie_source)
    frame_offset, frame_correlation = best_frame_offset(means_target, means_source, max_frame_offset)
    start = max(frame_offset, 0)
    stop = min(movie_target.shape[0], movie_source.shape[0] + frame_offset)
    _, image_target = frame_means_and_mean_image(_FrameRange(movie_target, start, stop))
    row_offset, col_offset, image_correlation = best_pixel_offset(image_target, image_source, max_pixel_offset)
    return Alignment(frame_offset, row_offset, col_offset, frame_correlation, image_correlation)


class _FrameRange:
    """Frames start..stop of a movie, indexed from 0."""

    def __init__(self, movie, start: int, stop: int):
        self._movie, self._start = movie, start
        self.shape = (stop - start, *movie.shape[1:])

    def __getitem__(self, item: slice):
        return self._movie[item.start + self._start:item.stop + self._start]


class AlignedMovie(LazyFrameLoader):
    """A source movie on the target's frames and pixels; NaN where the source has none."""

    def __init__(self, movie: ArrayLike, shape: tuple[int, int, int], alignment: Alignment):
        self._movie = movie
        self._shape = tuple(int(n) for n in shape)
        self._alignment = alignment

    @property
    def dtype(self):
        return np.float32

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def ndim(self) -> int:
        return 3

    def _compute_at_indices(self, indices) -> np.ndarray:
        frame_ids = np.atleast_1d(np.arange(self._shape[0])[indices])
        out = np.full((frame_ids.size, *self._shape[1:]), np.nan, np.float32)
        source_ids = frame_ids - self._alignment.frame_offset
        inside = (source_ids >= 0) & (source_ids < self._movie.shape[0])
        if not inside.any():
            return out
        _, height_source, width_source = self._movie.shape
        rows_target = np.arange(self._shape[1])
        cols_target = np.arange(self._shape[2])
        rows = rows_target[(rows_target + self._alignment.row_offset >= 0) & (rows_target + self._alignment.row_offset < height_source)]
        cols = cols_target[(cols_target + self._alignment.col_offset >= 0) & (cols_target + self._alignment.col_offset < width_source)]
        frames = frames_as_numpy(self._movie, source_ids[inside])
        out[np.ix_(np.flatnonzero(inside), rows, cols)] = frames[:, rows[:, None] + self._alignment.row_offset, cols[None, :] + self._alignment.col_offset]
        return out


class AlignedResults(BaseResults):
    """
    Another pipeline's results on a target's frames and pixels (see the module docstring). Sources with no pixel on
    the target are dropped; ``source_ids`` maps each kept source to its index in the original results.
    """

    def __init__(self, results, shape: tuple[int, int, int], alignment: Alignment, registered: ArrayLike | None = None,
                 shifts: np.ndarray | None = None):
        """
        Args:
            results (BaseResults | DemixingResults): the source pipeline's results
            shape (tuple[int, int, int]): the target's (frames, height, width)
            alignment (Alignment): where the source sits on the target
            registered (ArrayLike | None): the source's registered movie; None takes ``results.registered_array``
            shifts (np.ndarray | None): the source's registration shifts; None takes ``results.shifts``
        """
        self._results = results
        self._shape = tuple(int(n) for n in shape)
        self._alignment = alignment
        self._registered = registered if registered is not None else getattr(results, "registered_array", None)
        self._shifts = shifts if shifts is not None else getattr(results, "shifts", None)
        self.pipeline = getattr(results, "pipeline", "masknmf")

        num_frames, height, width = self._shape
        spatial = results.spatial_demixed.coalesce().cpu()
        pixels, sources = spatial.indices().numpy()
        _, height_source, width_source = results.shape
        rows = pixels // width_source - alignment.row_offset
        cols = pixels % width_source - alignment.col_offset
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        self._source_ids = np.unique(sources[inside])
        new_ids = np.full(spatial.shape[1], -1)
        new_ids[self._source_ids] = np.arange(self._source_ids.size)
        indices = np.stack([rows[inside] * width + cols[inside], new_ids[sources[inside]]])
        self._spatial_demixed = torch.sparse_coo_tensor(torch.from_numpy(indices), spatial.values()[torch.from_numpy(inside)],
                                                        (height * width, self._source_ids.size)).coalesce()
        self._temporal_demixed = self._place_traces(results.temporal_demixed)
        self._temporal_demixed_raw = None if results.temporal_demixed_raw is None else self._place_traces(results.temporal_demixed_raw)
        self._signals_array = SignalsArray.from_tensors((height, width), self._spatial_demixed, self._temporal_demixed)
        self._device = torch.device("cpu")

    def _place_traces(self, traces: torch.Tensor) -> torch.Tensor:
        """(source frames, sources) traces of the kept sources on the target's frames, 0 where the source has none."""
        placed = torch.zeros((self._shape[0], self._source_ids.size), dtype=traces.dtype)
        source_frames = np.arange(traces.shape[0])
        target_frames = source_frames + self._alignment.frame_offset
        inside = (target_frames >= 0) & (target_frames < self._shape[0])
        placed[torch.from_numpy(target_frames[inside])] = traces.cpu()[torch.from_numpy(source_frames[inside])][:, torch.from_numpy(self._source_ids)]
        return placed

    def _place_roi_averages(self, averages: torch.Tensor | None) -> torch.Tensor | None:
        """(sources, source frames) roi averages on the target's frames."""
        return None if averages is None else self._place_traces(averages.T).T.contiguous().to(self._device)

    def _place_movie(self, movie: ArrayLike | None) -> AlignedMovie | None:
        return None if movie is None else AlignedMovie(movie, self._shape, self._alignment)

    def to(self, new_device: str | torch.device):
        updated_device = torch.device(new_device)
        self._spatial_demixed = self._spatial_demixed.to(updated_device)
        self._temporal_demixed = self._temporal_demixed.to(updated_device)
        if self._temporal_demixed_raw is not None:
            self._temporal_demixed_raw = self._temporal_demixed_raw.to(updated_device)
        self._signals_array.to(updated_device)
        self._device = updated_device

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def alignment(self) -> Alignment:
        return self._alignment

    @property
    def source_results(self) -> BaseResults:
        return self._results

    @property
    def source_ids(self) -> np.ndarray:
        """(kept sources,), each kept source's index in the original results."""
        return self._source_ids

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def frame_rate(self) -> float | None:
        return getattr(self._results, "frame_rate", None)

    @property
    def spatial_demixed(self) -> SparseCOOTensor:
        return self._spatial_demixed

    @property
    def temporal_demixed(self) -> torch.Tensor:
        return self._temporal_demixed

    @property
    def temporal_demixed_raw(self) -> torch.Tensor | None:
        return self._temporal_demixed_raw

    @property
    def signals_array(self) -> SignalsArray:
        return self._signals_array

    @property
    def shifts(self) -> np.ndarray | None:
        """The source's registration shifts on the target's frames, NaN where the source has none."""
        shifts = self._shifts
        if shifts is None:
            return None
        placed = np.full((self._shape[0], *np.shape(shifts)[1:]), np.nan, np.float32)
        source_frames = np.arange(len(shifts))
        target_frames = source_frames + self._alignment.frame_offset
        inside = (target_frames >= 0) & (target_frames < self._shape[0])
        placed[target_frames[inside]] = np.asarray(shifts)[source_frames[inside]]
        return placed

    @property
    def registered_array(self) -> AlignedMovie | None:
        return self._place_movie(self._registered)

    @property
    def fluctuating_background_array(self) -> AlignedMovie | None:
        return self._place_movie(getattr(self._results, "fluctuating_background_array", None))

    @property
    def raw_residual_array(self) -> AlignedMovie | None:
        return self._place_movie(getattr(self._results, "raw_residual_array", None))

    @property
    def demixed_residual_array(self) -> AlignedMovie | None:
        return self._place_movie(getattr(self._results, "demixed_residual_array", None))

    @property
    def fluctuating_background_roi_averages(self) -> torch.Tensor | None:
        return self._place_roi_averages(getattr(self._results, "fluctuating_background_roi_averages", None))

    @property
    def residual_roi_averages(self) -> torch.Tensor | None:
        return self._place_roi_averages(getattr(self._results, "residual_roi_averages", None))
