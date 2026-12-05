import os
from collections.abc import Sequence
from functools import partial

import numpy as np
import scipy.optimize
import scipy.sparse
import torch

import masknmf
from masknmf.utils import display
from masknmf.demixing import CellStats
from masknmf.visualization.demixing_vis import _DEFAULT_ORDER, SingleSessionDemixingVis
from masknmf.visualization.imgui import GROUP_COLORS
from masknmf.visualization.imgui.scale import scale_figure

# a selected pair's two traces: the first pipeline orange, the second sky blue
_PIPELINE_COLORS = (GROUP_COLORS[0], GROUP_COLORS[3])
# a footprint with no match in the other pipeline, as the multisession viewer draws an unclustered roi
_UNMATCHED_COLOR = (0.45, 0.45, 0.45)
# a group's second-pipeline traces, darker than the first's in the same hue
_SECOND_SHADE = 0.55


def match_footprints(
    spatial_a: torch.Tensor, spatial_b: torch.Tensor, min_similarity: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Pair two pipelines' footprints one to one by the cosine similarity of their pixel weights (Hungarian assignment).

    Parameters
    ----------
    spatial_a : torch.Tensor
        Sparse (pixels, signals_a) footprints. Weights are compared by magnitude, so inverted footprints (ALI) match.
    spatial_b : torch.Tensor
        Sparse (pixels, signals_b) footprints over the same pixels.
    min_similarity : float
        Pairs less similar than this stay unmatched.

    Returns
    -------
    match_a : np.ndarray
        (signals_a,) the b signal paired with each a signal, -1 for none.
    match_b : np.ndarray
        (signals_b,) the a signal paired with each b signal, -1 for none.
    similarity_a : np.ndarray
        (signals_a,) similarity to the paired signal, or to the most similar one when unpaired.
    similarity_b : np.ndarray
        (signals_b,) the same for b.
    """
    if spatial_a.shape[0] != spatial_b.shape[0]:
        raise ValueError(f"footprints over {spatial_a.shape[0]} and {spatial_b.shape[0]} pixels: the fields of view differ")
    unit = []
    for spatial in (spatial_a, spatial_b):
        spatial = spatial.coalesce().cpu()
        rows, cols = spatial.indices().numpy()
        values = np.abs(spatial.values().numpy().astype(np.float64))
        matrix = scipy.sparse.csc_matrix((values, (rows, cols)), shape=tuple(spatial.shape))
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0))).ravel()
        unit.append(matrix @ scipy.sparse.diags(1.0 / np.maximum(norms, 1e-12)))
    similarity = (unit[0].T @ unit[1]).toarray()  ## (signals_a, signals_b)
    match_a = np.full(similarity.shape[0], -1, np.int64)
    match_b = np.full(similarity.shape[1], -1, np.int64)
    similarity_a = similarity.max(axis=1, initial=0.0)
    similarity_b = similarity.max(axis=0, initial=0.0)
    rows, cols = scipy.optimize.linear_sum_assignment(similarity, maximize=True)
    keep = similarity[rows, cols] >= min_similarity
    rows, cols = rows[keep], cols[keep]
    match_a[rows], match_b[cols] = cols, rows
    similarity_a[rows] = similarity_b[cols] = similarity[rows, cols]
    return match_a, match_b, similarity_a, similarity_b


class _PipelineVis(SingleSessionDemixingVis):
    """
    One pipeline's demixing viewer in a MultiResultDemixingVis: every tool of its own, and a selection that its partner
    mirrors through the footprint pairing. A selected signal plots its trace beside its partner's.
    """

    def __init__(self, *args, pipeline: str, first: bool, min_similarity: float, **kwargs):
        self.pipeline = pipeline
        self.partner = None
        self.match = None  # (signals,) the partner's signal paired with each of ours, -1 none; None while unpaired
        self.similarity = None
        self._first = first
        self._min_similarity = min_similarity
        self._pair_colors = None
        self._mirroring = False
        super().__init__(*args, **kwargs)

    def _load(self, opened, *args, **kwargs):
        # NOTE: the pairing indexes the old signals until it is redone, and _load selects a signal before it returns
        self.match = None
        if self.partner is not None:
            self.partner.match = None
        super()._load(opened, *args, **kwargs)
        if self.partner is not None:
            pair_viewers(self if self._first else self.partner, self.partner if self._first else self)

    def _sync_highlight(self):
        super()._sync_highlight()
        self._mirror()

    def _mirror(self):
        """Select in the partner the signals paired with our selection and group, and plot its traces."""
        partner = self.partner
        if partner is None or self.match is None or partner.match is None or self._mirroring or partner._mirroring:
            return
        partner._mirroring = True
        try:
            partner._group[:] = [int(self.match[k]) for k in self._group if isinstance(k, int) and self.match[k] >= 0]
            active = -1 if self._active_component is None else int(self.match[self._active_component])
            partner._active_component = active if active >= 0 else None
            partner._active_roi = partner._active_pixel = None
            if partner._active_component is not None:
                partner._order.reveal(active)
                partner._scroll_to_current = True
                if self._follow or partner._follow:
                    partner._center_on(active)
            partner._sync_highlight()
            partner._update_traces()
        finally:
            partner._mirroring = False

    def _signal_trace(self, k: int) -> np.ndarray:
        """Signal ``k``'s demixed trace scaled by its mean footprint weight, as the single-pipeline viewer plots it."""
        _ypix, _xpix, lam = self._footprints.footprints[k]
        return (float(lam.mean()) * self.demixing_results.temporal_demixed[:, k]).cpu().numpy()

    def _update_traces(self):
        """
        Each selected signal's trace and its partner's, first pipeline first. One pair: a color per pipeline; a group:
        a color per pair, the second pipeline's darker. A pixel average or drawn roi in the group plots as usual.
        """
        signals = [k for k in self._group if isinstance(k, int)]
        if not self._group and self._active_component is not None:
            signals = [self._active_component]
        if self.match is None or not self._show_traces or not signals or len(signals) != max(len(self._group), 1):
            super()._update_traces()
            return
        lines = []
        for i, k in enumerate(signals):
            pair = [(self, k), (self.partner, int(self.match[k]))]
            if not self._first:
                pair.reverse()
            for side, (viewer, j) in enumerate(pair):
                if j < 0:
                    continue
                if len(signals) == 1:
                    rgb = _PIPELINE_COLORS[side]
                else:
                    rgb = tuple(c * (_SECOND_SHADE if side else 1.0) for c in GROUP_COLORS[i % len(GROUP_COLORS)])
                lines.append((f"{viewer.pipeline} signal {j}", viewer._signal_trace(j), rgb))
        self._selected_signals = None
        self._traces.set("traces", lines)
        self._set_trace_mode("selection")

    def _selection_status(self) -> str:
        status = super()._selection_status()
        k = self._active_component
        if self.match is None or k is None or self._group:
            return status
        j = int(self.match[k])
        if j < 0:
            return f"{status}; no {self.partner.pipeline} match (best similarity {self.similarity[k]:.2f})"
        return f"{status}; {self.partner.pipeline} signal {j}, similarity {self.similarity[k]:.2f}"

    def _draw_roi_tools(self):
        super()._draw_roi_tools()
        # "color by: signal id" puts the id palette back; here a pair shares one color
        if self._color_by == "signal id" and self._footprints is not None and self._footprints.colors is not self._pair_colors:
            self._footprints.colors = self._pair_colors
            self._sync_highlight()


def pair_viewers(a: _PipelineVis, b: _PipelineVis):
    """
    Pair ``a``'s and ``b``'s signals by footprint (:func:`match_footprints`): a pair takes ``a``'s id color in both, an
    unpaired signal is gray, and each Signals table gets "sim" (sorted ascending, the worst pairs first) and "match".
    """
    a.match, b.match, a.similarity, b.similarity = match_footprints(
        a._ac_array.spatial_demixed, b._ac_array.spatial_demixed, a._min_similarity
    )
    palette = np.array([a._footprints.color(k) for k in range(len(a._footprints))], np.float32).reshape(-1, 3)
    for viewer, own, other in ((a, a.match, None), (b, b.match, palette)):
        colors = np.tile(np.asarray(_UNMATCHED_COLOR, np.float32), (len(own), 1))
        paired = own >= 0
        colors[paired] = palette[paired] if other is None else other[own[paired]]
        viewer._pair_colors = colors
        if viewer._color_by == "signal id":
            viewer._footprints.colors = colors
        values = np.column_stack([viewer.similarity, np.where(paired, own, np.nan)])
        viewer.add_cell_stats(CellStats(("sim", "match"), values))
        viewer._sync_highlight()
    display(f"{int((a.match >= 0).sum())} pairs: {len(a.match)} {a.pipeline} and {len(b.match)} {b.pipeline} signals")


def _follow_time(indices, current):
    """Move ``indices`` to the time ``current`` holds, unless it is there: the two viewers drive each other."""
    if indices["time"] != current["time"]:
        indices.set({"time": current["time"]})


class MultiResultDemixingVis:
    """
    Two pipelines' results on one movie (masknmf and caiman, GIAnT, suite2p, miniALI or ALI, or two masknmf runs),
    each in a full demixing viewer of its own window, kept in step: the time, the pan and zoom, and the selection.

    The signals are paired one to one by footprint similarity (:func:`match_footprints`). Selecting a signal or a group
    in either viewer selects the paired signals in the other, and both trace plots show each pair's traces, the first
    pipeline's first: "<pipeline> signal <id>" twice, a color per pipeline. A pair takes the first pipeline's id color in
    both viewers, an unpaired signal is gray ("color by" recolors as usual). Each Signals table gets "sim" (similarity to
    the paired signal, or to the most similar one when unpaired), sorted ascending so the worst pairs come first, and
    "match" (the paired signal's id). Curation, Demix and loading another file work in each viewer as on its own; the
    pairing is redone after either reloads.

    Parameters
    ----------
    results_paths : Sequence[str | os.PathLike]
        Two results files, or paths an adapter reads. The results must share frame count and field of view.
    names : Sequence[str], optional
        A name per pipeline for titles and trace labels. ``None`` takes the pipelines' own, numbered when they repeat.
    raw : masknmf.ArrayLike | np.ndarray | str | os.PathLike, optional
        The raw movie for both viewers. ``None`` lets each find its own, as the single viewer does.
    min_similarity : float
        Footprints less similar than this are not paired.
    frame_rate : float, optional
        Frames per second for the time axis. ``None`` takes the first results' own, else frame numbers.
    device : str
        Torch device for both results.
    canvases : Sequence, optional
        A rendercanvas per viewer. ``None`` opens a window each.
    """

    def __init__(
        self,
        results_paths: Sequence[str | os.PathLike],
        names: Sequence[str] | None = None,
        raw: masknmf.ArrayLike | np.ndarray | str | os.PathLike | None = None,
        min_similarity: float = 0.5,
        frame_rate: float | None = None,
        device: str = "cpu",
        canvases: Sequence | None = None,
    ):
        if len(results_paths) != 2:
            raise ValueError(f"two results to compare, got {len(results_paths)}")
        openeds = [masknmf.io.OpenedResults.open(path, raw=raw, device=device) for path in results_paths]
        for path, opened in zip(results_paths, openeds):
            if not hasattr(opened.results, "signals_array"):
                raise ValueError(f"{path} holds no demixed signals")
        shapes = [tuple(opened.results.shape) for opened in openeds]
        if shapes[0] != shapes[1]:
            raise ValueError(f"the results cover movies of shape {shapes[0]} and {shapes[1]}; they must be the same movie")
        if names is None:
            names = [getattr(opened.results, "pipeline", "masknmf") for opened in openeds]
            if names[0] == names[1]:
                names = [f"{name} {i + 1}" for i, name in enumerate(names)]
        if frame_rate is None:
            frame_rate = getattr(openeds[0].results, "frame_rate", None)
        frame_timings = None if frame_rate is None else np.arange(shapes[0][0]) / frame_rate
        canvases = [None, None] if canvases is None else canvases

        self._viewers = [
            _PipelineVis(
                opened.results,
                results_path=path,
                raw=opened.raw,
                registered=opened.registered,
                frame_timings=frame_timings,
                time_unit=None if frame_rate is None else "s",
                device=device,
                canvas=canvas,
                panel_names={movie: f"{name} {movie}" for movie in _DEFAULT_ORDER},
                pipeline=name,
                first=i == 0,
                min_similarity=min_similarity,
            )
            for i, (path, opened, name, canvas) in enumerate(zip(results_paths, openeds, names, canvases))
        ]
        a, b = self._viewers
        a.partner, b.partner = b, a
        pair_viewers(a, b)
        for viewer, other in ((a, b), (b, a)):
            viewer.reference_index.add_event_handler(partial(_follow_time, other.reference_index))
            controller = viewer.figure[next(iter(viewer._panels))].controller
            for panel in other._panels:
                controller.add_camera(other.figure[panel].camera)
            viewer.figure.canvas.set_title(f"{viewer.pipeline} - {os.path.basename(str(viewer._results_path))}")

    @property
    def viewers(self) -> list[SingleSessionDemixingVis]:
        """The two pipelines' viewers, in ``results_paths`` order."""
        return self._viewers

    def show(self):
        for viewer in self._viewers:
            scale_figure(viewer.figure)
        return tuple(viewer.fov_widget.show() for viewer in self._viewers)

    def close(self):
        for viewer in self._viewers:
            viewer.close()
