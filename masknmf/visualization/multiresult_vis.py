import os
from collections import OrderedDict
from collections.abc import Sequence

import fastplotlib as fpl
import numpy as np
import scipy.optimize
import scipy.sparse
import torch
from imgui_bundle import imgui

import masknmf
from masknmf.utils import display
from masknmf.demixing import CellStats
from masknmf.demixing._adapters import Alignment, AlignedResults, estimate_alignment
from masknmf.arrays import SwitchableArray
from masknmf.visualization.demixing_vis import _DEFAULT_ORDER, SingleSessionDemixingVis
from masknmf.visualization.imgui import GROUP_COLORS, SourceRightClickMenu, tooltip
from masknmf.visualization.summary_widget import SummaryImageViewer

# a selected pair's two traces: the first pipeline orange, the second sky blue
_PIPELINE_COLORS = (GROUP_COLORS[0], GROUP_COLORS[3])
# a footprint with no match in the other pipeline, as the multisession viewer draws an unclustered roi
_UNMATCHED_COLOR = (0.45, 0.45, 0.45)
# a group's second-pipeline traces, darker than the first's in the same hue
_SECOND_SHADE = 0.55
# the movie kinds both panels can show, the first both pipelines have opening
_COMPARE_ORDER = (*_DEFAULT_ORDER, "raw residual")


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
    One pipeline's demixing viewer in a MultiResultDemixingVis, on one panel of a shared figure. The first (no
    ``host``) opens the figure, the trace plot and the Tools window; the second draws its panel into the host's
    figure and plots into the host's traces. A selection in either is mirrored in the other through the footprint
    pairing, and a selected signal plots its trace beside its partner's.
    """

    def __init__(self, *args, pipeline: str, min_similarity: float, host: "_PipelineVis | None" = None, **kwargs):
        self.pipeline = pipeline
        self.partner = host
        self.match = None  # (signals,) the partner's signal paired with each of ours, -1 none; None while unpaired
        self.similarity = None
        self._first = host is None
        self._min_similarity = min_similarity
        self._pair_colors = None
        self._mirroring = False
        self._table_partner = False  # the Signals tab lists the partner's signals
        super().__init__(*args, **kwargs)

    def _build_widget(self, sources, order, frame_timings):
        if self._first:
            self._panels = OrderedDict([("1", SwitchableArray(sources, self._shape))])
            self._panels["1"].current = order[0]
            self._ndw_fov = fpl.NDWidget(
                self._ref_range,
                extents={"1": (0.0, 0.5, 0.0, 1.0), "2": (0.5, 1.0, 0.0, 1.0)},
                names=["1", "2"],
                controller_ids=[("1", "2")],
                size=(1400, 900),
                canvas=self._canvas,
            )
            self._ndw_fov.figure.set_imgui_right_click(SourceRightClickMenu(self._panel_choices, self._set_source))
            self._summary = SummaryImageViewer(self._ndw_fov.figure, title="Static images")
        else:
            self._panels = OrderedDict([("2", SwitchableArray(sources, self._shape))])
            self._panels["2"].current = order[0]
            self._ndw_fov = self.partner._ndw_fov
            self._summary = self.partner._summary
        self._reference_index = self._ndw_fov.indices
        self._add_panels(frame_timings)

    def _build_traces(self, panels, frame_timings):
        if self._first:
            super()._build_traces(panels, frame_timings)
        else:
            self._traces = self.partner._traces

    def _add_tools(self):
        if self._first:
            super()._add_tools()
        else:
            self._fov_subplot.tooltip.enabled = False
            self._fov_subplot.toolbar = False

    def _panel_choices(self, panel: str) -> tuple[list, str]:
        if panel in self._panels:
            return super()._panel_choices(panel)
        return self.partner._panel_choices(panel)

    def _set_source(self, panel: str, name: str):
        if panel in self._panels:
            super()._set_source(panel, name)
        else:
            self.partner._set_source(panel, name)

    def _load(self, opened, *args, **kwargs):
        # NOTE: the pairing indexes the old signals until it is redone, and _load selects a signal before it returns
        self.match = None
        if self.partner is not None:
            self.partner.match = None
        super()._load(opened, *args, **kwargs)
        if self.partner is not None and self.partner._footprints is not None:
            pair_viewers(self if self._first else self.partner, self.partner if self._first else self)

    def _sync_highlight(self):
        super()._sync_highlight()
        self._mirror()

    def _mirror(self):
        """Select in the partner the signals paired with our selection and group, and plot the pairs."""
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

    def _movies(self) -> OrderedDict:
        """
        The single viewer's movies plus each pipeline's residual against its registered movie, "raw residual": masknmf's
        own residual is against its compressed movie, and another pipeline's is against the movie it demixed.
        """
        movies = super()._movies()
        name_residual, name_raw = (self._panel_names.get(name, name) for name in ("residual", "raw residual"))
        if self._is_masknmf_result:
            if self.demixing_results.raw_residual_array is not None:
                movies[name_raw] = self.demixing_results.raw_residual_array
            return movies
        return OrderedDict((name_raw if name == name_residual else name, movie) for name, movie in movies.items())

    def _signal_trace(self, k: int) -> np.ndarray:
        """
        Signal ``k``'s demixed trace less its median, over its standard deviation. Pipelines put traces in their own
        units (suite2p F, masknmf movie units), so only this compares. The standard deviation, as GIAnT's and caiman's
        denoised traces are 0 at most frames, which makes their median absolute deviation 0.
        """
        trace = self.demixing_results.temporal_demixed[:, k].double().cpu().numpy()
        return (trace - np.median(trace)) / max(float(trace.std()), 1e-12)

    def _update_traces(self):
        """
        Each selected signal's trace and its partner's, first pipeline first. One pair: a color per pipeline; a group:
        a color per pair, the second pipeline's darker. A pixel average or drawn roi in the group plots as usual.
        """
        signals = [k for k in self._group if isinstance(k, int)]
        if not self._group and self._active_component is not None:
            signals = [self._active_component]
        if not self._show_traces or not signals or len(signals) != max(len(self._group), 1):
            super()._update_traces()
            return
        lines = []
        for i, k in enumerate(signals):
            ## NOTE: before pairing (the first selection while loading) a signal plots alone; the single viewer's
            ## lines would compute roi averages, a pass over the whole movie for another pipeline's results
            pair = [(self, k), (self.partner, -1 if self.match is None else int(self.match[k]))]
            if not self._first:
                pair.reverse()
            for side, (viewer, j) in enumerate(pair):
                if j < 0:
                    continue
                if len(signals) == 1:
                    rgb = _PIPELINE_COLORS[side]
                else:
                    rgb = tuple(c * (_SECOND_SHADE if side else 1.0) for c in GROUP_COLORS[i % len(GROUP_COLORS)])
                lines.append((f"{viewer.pipeline} signal {j} (z)", viewer._signal_trace(j), rgb))
        self._selected_signals = None
        # z-scores share no scale with the single-pipeline lines plotted before: refit
        self._traces.set("traces", lines, fit=True)
        self._set_trace_mode("selection")

    def _clear_traces(self):
        # the shared plot: a pipeline with no compressed movie clears it all the same
        self._active_pixel = None
        self._traces.set("traces", [])
        self._set_trace_mode("normal")

    def _selection_status(self) -> str:
        status = super()._selection_status()
        k = self._active_component
        if self.match is None or k is None or self._group:
            return f"{self.pipeline}: {status}"
        j = int(self.match[k])
        if j < 0:
            return f"{self.pipeline}: {status}; no {self.partner.pipeline} match (best similarity {self.similarity[k]:.2f})"
        return f"{self.pipeline}: {status}; {self.partner.pipeline} signal {j}, similarity {self.similarity[k]:.2f}"

    def _draw_signal_tab(self):
        """A switch between the two pipelines' tables over the table it picks."""
        for side, viewer in enumerate((self, self.partner)):
            if side:
                imgui.same_line()
            if imgui.radio_button(f"{viewer.pipeline}##table{side}", self._table_partner == bool(side)):
                self._table_partner = bool(side)
        tooltip("the Signals table of either pipeline; picking a row selects its pair in the other panel too")
        if self._table_partner:
            SingleSessionDemixingVis._draw_signal_tab(self.partner)
        else:
            super()._draw_signal_tab()

    def _step(self, delta: int):
        if self._table_partner:
            SingleSessionDemixingVis._step(self.partner, delta)
        else:
            super()._step(delta)

    def _draw_side_panel(self):
        super()._draw_side_panel()
        self._share_overlay()

    def _share_overlay(self):
        """
        Put the Overlay section's settings and "color by" on the partner's panel too. "color by: signal id" puts back
        the pair colors in both; a column the partner lacks colors it by pair.
        """
        partner = self.partner
        if self._color_by == "signal id" and self._footprints.colors is not self._pair_colors:
            self._footprints.colors = self._pair_colors
            SingleSessionDemixingVis._sync_highlight(self)
        settings = {name: getattr(self, name) for name in _OVERLAY_SETTINGS}
        color_by = self._color_by if self._color_by in partner._order.columns else "signal id"
        if partner._color_by == color_by and all(getattr(partner, name) == value for name, value in settings.items()):
            return
        for name, value in settings.items():
            setattr(partner, name, value)
        partner._color_by = color_by
        if color_by == "signal id":
            partner._footprints.colors = partner._pair_colors
        else:
            partner._footprints.recolor(partner._order.columns[color_by])
        partner._style_contours()
        SingleSessionDemixingVis._sync_highlight(partner)


# the Overlay section's switches and opacities, shared by both panels
_OVERLAY_SETTINGS = (
    "_show_masks", "_mask_opacity", "_masks_by_peak", "_show_selected_masks", "_selected_mask_opacity",
    "_show_contours", "_contour_opacity", "_show_selected_contours", "_selected_contour_opacity",
)


def pair_viewers(a: _PipelineVis, b: _PipelineVis):
    """
    Pair ``a``'s and ``b``'s signals by footprint (:func:`match_footprints`): a pair takes ``a``'s id color in both, an
    unpaired signal is gray, and each Signals table gets "sim" (sorted ascending, the worst pairs first) and "match".
    Both pipelines' shifts share the shift panel, ``b``'s darker.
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
        SingleSessionDemixingVis._sync_highlight(viewer)
    shifts = [
        (f"{viewer.pipeline} {label}", trace, tuple(c * (_SECOND_SHADE if side else 1.0) for c in rgb))
        for side, viewer in enumerate((a, b))
        for label, trace, rgb in viewer._shift_lines or []
    ]
    if "shift (px)" in a._traces.panels:
        a._traces.set("shift (px)", shifts)
    display(f"{int((a.match >= 0).sum())} pairs: {len(a.match)} {a.pipeline} and {len(b.match)} {b.pipeline} signals")


def open_pair(
    results_paths: Sequence[str | os.PathLike],
    raws: Sequence,
    alignment: Alignment | None = None,
    device: str = "cpu",
) -> list[masknmf.io.OpenedResults]:
    """
    Open two pipelines' results of one recording on the first's frames and pixels.

    The second gets the first's registered movie when it demixes the movie it is given (``fits_raw``), has none of
    its own and matches the first's shape. Results of another shape are placed on the first's frames and pixels by
    ``alignment``, estimated from the two registered movies when ``None``.

    Raises
    ------
    ValueError
        If either holds no demixed signals, or the shapes differ and either has no registered movie to align by.
    """
    from masknmf.demixing._adapters import adapter_for

    first = masknmf.io.OpenedResults.open(results_paths[0], raw=raws[0], device=device)
    # masknmf's residual against its registered movie needs the movie on the results
    if isinstance(first.results, masknmf.DemixingResults) and first.results.motion_corrected_array is None and first.registered is not None:
        first.results.motion_corrected_array = first.registered
    adapter = adapter_for(results_paths[1])
    second = None
    if raws[1] is None and adapter is not None and adapter.fits_raw and first.registered is not None:
        results, movie, skipped = adapter.from_path(results_paths[1], raw=first.registered, device=device)
        if movie is not None and not skipped:
            display(f"{adapter.pipeline}: the movie it demixed is {getattr(first.results, 'pipeline', 'masknmf')}'s registered movie")
            second = masknmf.io.OpenedResults.resolve(results, registered=first.registered, device=device)
    if second is None:
        second = masknmf.io.OpenedResults.open(results_paths[1], raw=raws[1], device=device)
    for path, opened in zip(results_paths, (first, second)):
        if not hasattr(opened.results, "signals_array"):
            raise ValueError(f"{path} holds no demixed signals")

    shape = tuple(int(n) for n in first.results.shape)
    if tuple(int(n) for n in second.results.shape) != shape:
        if alignment is None:
            movies = [opened.registered if opened.registered is not None else opened.raw for opened in (first, second)]
            if any(movie is None for movie in movies):
                raise ValueError(f"the results cover movies of shape {shape} and {tuple(second.results.shape)}, and "
                                 "aligning them needs both registered movies; pass the raw movies, or the alignment")
            alignment = estimate_alignment(movies[0], movies[1])
        display(f"{getattr(second.results, 'pipeline', 'masknmf')} placed on {getattr(first.results, 'pipeline', 'masknmf')}'s frames and pixels: "
                f"frame offset {alignment.frame_offset} (brightness correlation {alignment.frame_correlation:.3f}), "
                f"pixel offset ({alignment.row_offset}, {alignment.col_offset}) (mean image correlation {alignment.image_correlation:.3f})")
        aligned = AlignedResults(second.results, shape, alignment, registered=second.registered, shifts=second.shifts)
        second = masknmf.io.OpenedResults.resolve(aligned, device=device)
    return [first, second]


class MultiResultDemixingVis:
    """
    Two pipelines' results on one movie (masknmf and caiman, GIAnT, suite2p, miniALI or ALI, or two masknmf runs) in
    one window: a panel per pipeline, each with its own masks, contours, movies and colorbar, one shared trace plot,
    and one Tools window whose Curation tab and Overlay settings act on both panels.

    The signals are paired one to one by footprint similarity (:func:`match_footprints`). Clicking a signal in either
    panel, or picking a row in either pipeline's Signals table (the switch on top of the tab), selects its pair in the
    other panel, and the trace plot shows each pair's traces, the first pipeline's first: "<pipeline> signal <id>"
    twice, each a robust z-score (pipelines' trace units differ), a color per pipeline. A pair takes the first pipeline's id color in both panels, an unpaired signal is gray.
    Each Signals table gets "sim" (similarity to the paired signal, or to the most similar one when unpaired), sorted
    ascending so the worst pairs come first, and "match" (the paired signal's id). The panels pan and zoom together and
    share the time slider; both pipelines' shifts share the shift panel. Curation, Demix and File > load results act on
    the first pipeline, and the pairing is redone after it reloads.

    Parameters
    ----------
    results_paths : Sequence[str | os.PathLike]
        Two results files, or paths an adapter reads, of one recording.
    names : Sequence[str], optional
        A name per pipeline for titles and trace labels. ``None`` takes the pipelines' own, numbered when they repeat.
    raws : Sequence, optional
        The raw movie of each, an array or a path; ``None`` for one lets it find its own, as the single viewer does.
        When the second is another pipeline that demixes the movie it is given (caiman, minian) and has none, it gets
        the first's registered movie: such pipelines are run on masknmf's registration, and their background and
        residual are computed from it.
    alignment : Alignment, optional
        Where the second results sit on the first's frames and pixels, when their movies differ in shape (GIAnT pads
        its canvas and starts after masknmf's bad frames). ``None`` estimates it from the two registered movies.
    min_similarity : float
        Footprints less similar than this are not paired.
    frame_rate : float, optional
        Frames per second for the time axis. ``None`` takes the first results' own, else frame numbers.
    device : str
        Torch device for both results.
    canvas : optional
        The rendercanvas the window draws on. ``None`` opens a window.
    """

    def __init__(
        self,
        results_paths: Sequence[str | os.PathLike],
        names: Sequence[str] | None = None,
        raws: Sequence[masknmf.ArrayLike | np.ndarray | str | os.PathLike | None] | None = None,
        alignment: Alignment | None = None,
        min_similarity: float = 0.5,
        frame_rate: float | None = None,
        device: str = "cpu",
        canvas=None,
    ):
        if len(results_paths) != 2:
            raise ValueError(f"two results to compare, got {len(results_paths)}")
        raws = [None, None] if raws is None else list(raws)
        openeds = open_pair(results_paths=results_paths, raws=raws, alignment=alignment, device=device)
        shapes = [tuple(int(n) for n in opened.results.shape) for opened in openeds]
        if names is None:
            names = [getattr(opened.results, "pipeline", "masknmf") for opened in openeds]
            if names[0] == names[1]:
                names = [f"{name} {i + 1}" for i, name in enumerate(names)]
        if frame_rate is None:
            frame_rate = next((rate for opened in openeds if (rate := getattr(opened.results, "frame_rate", None)) is not None), None)
        frame_timings = None if frame_rate is None else np.arange(shapes[0][0]) / frame_rate

        self._viewers = []
        for path, opened, name in zip(results_paths, openeds, names):
            self._viewers.append(
                _PipelineVis(
                    opened.results,
                    results_path=path,
                    raw=opened.raw,
                    registered=opened.registered,
                    frame_timings=frame_timings,
                    time_unit=None if frame_rate is None else "s",
                    device=device,
                    canvas=canvas,
                    panel_names={movie: f"{name} {movie}" for movie in _COMPARE_ORDER},
                    pipeline=name,
                    min_similarity=min_similarity,
                    host=self._viewers[0] if self._viewers else None,
                )
            )
        a, b = self._viewers
        # the second viewer's _load paired them; with the partner set, the selection now mirrors and plots its pair
        a.partner = b
        # both panels open on the first movie kind both pipelines have
        kinds = [{name.removeprefix(f"{vis.pipeline} ") for name in vis._movies()} for vis in (a, b)]
        common = next((kind for kind in _COMPARE_ORDER if kind in kinds[0] & kinds[1]), None)
        if common is not None:
            for vis in (a, b):
                vis._set_source(next(iter(vis._panels)), f"{vis.pipeline} {common}")
        a._sync_highlight()
        a._update_traces()
        a.figure.canvas.set_title(f"{a.pipeline} vs {b.pipeline}")

    @property
    def viewers(self) -> list[SingleSessionDemixingVis]:
        """The two pipelines' viewers, in ``results_paths`` order; they share one figure."""
        return self._viewers

    @property
    def figure(self) -> fpl.Figure:
        return self._viewers[0].figure

    def show(self):
        return self._viewers[0].show()

    def close(self):
        self._viewers[0].close()
