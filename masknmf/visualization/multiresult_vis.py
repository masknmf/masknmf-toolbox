import os
from collections import OrderedDict
from collections.abc import Sequence

import fastplotlib as fpl
import numpy as np
import scipy.ndimage
import scipy.optimize
import scipy.sparse
import scipy.sparse.csgraph
import scipy.spatial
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


# the masknmf paper's matching rules (masknmf-paper-analyses, dev/scripts): CNMF-E, minian, miniALI and ALI pairs are
# one-to-one footprint matches whose traces also correlate (voltage_comparison.match_components), on the demixed traces
# for calcium and on the spike bands for voltage; suite2p pairs by centroid (scripts/common.match_sources); any other
# pipeline (GIAnT) by footprint alone (figure_match_giant.pair_sources)
_TRACE_RULES = {"caiman": "calcium", "minian": "calcium", "miniali": "voltage", "ali": "voltage"}
_MIN_CORRELATION = 0.5
_FRAMES_SPIKE_BAND = 25  # voltage_comparison.compute_spike_band: 31 ms at 800 Hz
_DISTANCE_MATCH_MAX_PX = 4.0  # common.DISTANCE_MATCH_MAX_PX
_FRACTION_OF_PEAK_CENTROID = 0.2  # common.FRACTION_OF_PEAK_CENTROID, for the first pipeline's footprints
# figure_hotspot_union.MIN_COSINE_GROUP: an unpaired signal this similar to its most similar signal of the other
# pipeline is a piece of it, so a source one pipeline splits shows as one signal and its pieces
_MIN_COSINE_PIECE = 0.3
# voltage_comparison.find_clusters, the hotspots of hotspot_spikes: both pipelines' centroids linked within this radius,
# kept when either pipeline has this many signals in the group
_RADIUS_HOTSPOT_PX = 10.0
_MIN_SIGNALS_HOTSPOT = 3
# the Signals table's "show" choices: each keeps some rows and sorts them by a column, ascending or not
_PRESETS = {
    "all": None,
    "split": ("pieces", False),
    "low r": ("r", True),
    "unpaired": ("sim", False),
    "hotspots": ("spot", True),
}
# Signals table columns holding signal ids or counts, printed as whole numbers
_INTEGER_COLUMNS = ("match", "on", "pieces", "spot")


def _footprint_matrix(spatial: torch.Tensor) -> scipy.sparse.csc_matrix:
    """(pixels, signals) footprint magnitudes as scipy, so inverted footprints (ALI) compare like any other."""
    spatial = spatial.coalesce().cpu()
    rows, cols = spatial.indices().numpy()
    values = np.abs(spatial.values().numpy().astype(np.float64))
    return scipy.sparse.csc_matrix((values, (rows, cols)), shape=tuple(spatial.shape))


def footprint_cosine(spatial_a: torch.Tensor, spatial_b: torch.Tensor) -> np.ndarray:
    """
    Cosine similarity of every footprint of a with every footprint of b, by the magnitude of their pixel weights.

    Parameters
    ----------
    spatial_a, spatial_b : torch.Tensor
        Sparse (pixels, signals) footprints over the same pixels.

    Returns
    -------
    np.ndarray
        (signals_a, signals_b).
    """
    if spatial_a.shape[0] != spatial_b.shape[0]:
        raise ValueError(f"footprints over {spatial_a.shape[0]} and {spatial_b.shape[0]} pixels: the fields of view differ")
    unit = []
    for spatial in (spatial_a, spatial_b):
        matrix = _footprint_matrix(spatial)
        norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0))).ravel()
        unit.append(matrix @ scipy.sparse.diags(1.0 / np.maximum(norms, 1e-12)))
    return (unit[0].T @ unit[1]).toarray()


def match_footprints(cosine: np.ndarray, min_cosine: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """
    One-to-one pairs maximizing the summed cosine (Hungarian), kept at min_cosine or above: the paper's GIAnT rule.

    Returns
    -------
    tuple
        Paired rows (a) and columns (b).
    """
    rows, cols = scipy.optimize.linear_sum_assignment(cosine, maximize=True)
    keep = cosine[rows, cols] >= min_cosine
    return rows[keep], cols[keep]


def match_components(
    cosine: np.ndarray, traces_a: np.ndarray, traces_b: np.ndarray, min_cosine: float = 0.5,
    min_correlation: float = _MIN_CORRELATION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    One-to-one pairs maximizing the summed cosine among pairs at min_cosine or above, then dropped when their traces
    correlate below min_correlation: ``voltage_comparison.match_components`` of the paper.

    Parameters
    ----------
    traces_a, traces_b : np.ndarray
        (frames, signals) traces the correlation is taken on.

    Returns
    -------
    tuple
        Paired rows (a), columns (b), their trace correlations, and the number of pairs before the correlation check.
    """
    allowed = np.where(cosine >= min_cosine, cosine, 0.0)
    rows, cols = scipy.optimize.linear_sum_assignment(allowed, maximize=True)
    keep = allowed[rows, cols] > 0
    rows, cols = rows[keep], cols[keep]
    correlation = correlate_columns(traces_a[:, rows], traces_b[:, cols])
    keep = correlation >= min_correlation
    return rows[keep], cols[keep], correlation[keep], int(rows.size)


def correlate_columns(traces_a: np.ndarray, traces_b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of (frames, n) ``traces_a`` with the same column of ``traces_b``, (n,)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        standardized_a = (traces_a - traces_a.mean(0)) / traces_a.std(0)
        standardized_b = (traces_b - traces_b.mean(0)) / traces_b.std(0)
    return (standardized_a * standardized_b).mean(0)


def compute_centroids(spatial: torch.Tensor, width: int, fraction: float = 0.0) -> np.ndarray:
    """(signals, 2) weighted (row, col) centroids, over the pixels at ``fraction`` of each footprint's peak or above."""
    matrix = _footprint_matrix(spatial)
    peaks = matrix.max(axis=0).toarray().ravel()
    matrix = matrix.multiply(matrix >= fraction * peaks[None, :]).tocsc()
    rows_pixel, cols_pixel = np.divmod(np.arange(matrix.shape[0]), width)
    weight = np.maximum(np.asarray(matrix.sum(axis=0)).ravel(), 1e-12)
    return np.stack([matrix.T @ rows_pixel / weight, matrix.T @ cols_pixel / weight], axis=1)


def match_centroids(spatial_a: torch.Tensor, spatial_b: torch.Tensor, width: int) -> tuple[np.ndarray, np.ndarray]:
    """
    One-to-one pairs of weighted centroids within ``_DISTANCE_MATCH_MAX_PX``, nearest overall (Hungarian):
    ``common.match_sources`` of the paper. a's centroids weigh only pixels at ``_FRACTION_OF_PEAK_CENTROID`` of the
    footprint's peak or above, b's every pixel (suite2p's lam). The two are on one canvas, so no shift is estimated.

    Returns
    -------
    tuple
        Paired rows (a) and columns (b).
    """
    centroids = (compute_centroids(spatial_a, width, _FRACTION_OF_PEAK_CENTROID), compute_centroids(spatial_b, width))
    distances = np.linalg.norm(centroids[0][:, None] - centroids[1][None], axis=-1)  ## (signals_a, signals_b)
    rows, cols = scipy.optimize.linear_sum_assignment(np.where(distances <= _DISTANCE_MATCH_MAX_PX, distances, 1e6))
    keep = distances[rows, cols] <= _DISTANCE_MATCH_MAX_PX
    return rows[keep], cols[keep]


def find_hotspots(centroids_a: np.ndarray, centroids_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Hotspots: groups of both pipelines' centroids linked within ``_RADIUS_HOTSPOT_PX`` (single linkage), kept when
    either pipeline has ``_MIN_SIGNALS_HOTSPOT`` signals in the group (``voltage_comparison.find_clusters``).

    Returns
    -------
    tuple
        The hotspot of each a and each b signal, -1 for none; hotspots are numbered by signal count, largest 0.
    """
    points = np.vstack([centroids_a, centroids_b])
    pairs = scipy.spatial.cKDTree(points).query_pairs(r=_RADIUS_HOTSPOT_PX, output_type="ndarray")
    graph = scipy.sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points)))
    _, labels = scipy.sparse.csgraph.connected_components(graph, directed=False)
    labels_a, labels_b = labels[: len(centroids_a)], labels[len(centroids_a) :]
    counts_a, counts_b = (np.bincount(labels_side, minlength=len(points)) for labels_side in (labels_a, labels_b))
    kept = np.flatnonzero(np.maximum(counts_a, counts_b) >= _MIN_SIGNALS_HOTSPOT)
    kept = kept[np.argsort(-(counts_a + counts_b)[kept], kind="stable")]
    number = np.full(len(points), -1)
    number[kept] = np.arange(len(kept))
    return number[labels_a], number[labels_b]


def compute_spike_band(traces: np.ndarray) -> np.ndarray:
    """(frames, signals) traces less their running median over ``_FRAMES_SPIKE_BAND`` frames: spikes and fast noise."""
    return traces - scipy.ndimage.median_filter(traces, size=(_FRAMES_SPIKE_BAND, 1), mode="nearest")


def find_pieces(cosine: np.ndarray, match_a: np.ndarray, match_b: np.ndarray) -> tuple[list, np.ndarray]:
    """
    The b signals on each a signal: its pair first, then the unpaired b signals whose most similar a signal it is, at
    ``_MIN_COSINE_PIECE`` or above (``figure_hotspot_union.group_rows``), most similar first.

    Returns
    -------
    pieces : list
        One list of b signals per a signal.
    host_b : np.ndarray
        (signals_b,) the a signal an unpaired b signal is a piece of, -1 for none; a paired b signal's pair.
    """
    host_b = match_b.copy()
    if cosine.shape[0] > 0:
        best = np.argmax(cosine, axis=0)
        is_piece = (match_b < 0) & (cosine[best, np.arange(cosine.shape[1])] >= _MIN_COSINE_PIECE)
        host_b[is_piece] = best[is_piece]
    pieces = [[] if j < 0 else [int(j)] for j in match_a]
    for j in np.argsort(-cosine.max(axis=0, initial=0.0)):
        if match_b[j] < 0 and host_b[j] >= 0:
            pieces[host_b[j]].append(int(j))
    return pieces, host_b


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
        self.correlation = None  # (signals,) trace correlation with the paired signal, NaN when unpaired or not checked
        self.pieces = None  # first pipeline: per signal, the partner's signals on it, its pair first (find_pieces)
        self.host = None  # second pipeline: per signal, its pair or the first pipeline's signal it is a piece of, -1 none
        self._first = host is None
        self._min_similarity = min_similarity
        self._pair_colors = None
        self._mirroring = False
        self._table_partner = False  # the Signals tab lists the partner's signals
        self.hotspot = None  # (signals,) the hotspot of each signal (find_hotspots), -1 none
        self._preset = "all"  # the Signals table's "show" choice (_PRESETS)
        self._preset_rows = {}  # each _PRESETS name -> (signals,) bool, the rows it keeps; set by pair_viewers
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
        k = self._active_component
        if k is not None and self._order is not None and self._order.keep is not None and not self._order.keep[k]:
            ## NOTE: a selection the "show" choice hides would leave the table cursor on another row
            self._apply_preset("all")
            self._order.goto(k)
        super()._sync_highlight()
        self._mirror()

    def _partners(self, k: int) -> list[int]:
        """
        The partner's signals that go with our signal ``k``. For the first pipeline: its pair, then the partner's pieces
        on it. For the second: its pair, or else the first pipeline's signal it is a piece of.
        """
        if self._first:
            return list(self.pieces[k])
        return [] if self.host[k] < 0 else [int(self.host[k])]

    def _center_on(self, component: int):
        """Center our panel on ``component`` and give the partner's panel the same view."""
        super()._center_on(component)
        ## NOTE: the shared controller moves both cameras only on mouse input, not when one is set from code
        if self.partner is not None:
            self.partner._fov_subplot.camera.set_state(self._fov_subplot.camera.get_state())

    def _mirror(self):
        """
        Select in the partner the signals that go with our selection and group (:meth:`_partners`), and plot them. A
        first-pipeline signal split into pieces selects all of them as the partner's group.
        """
        partner = self.partner
        if partner is None or self.match is None or partner.match is None or self._mirroring or partner._mirroring:
            return
        partner._mirroring = True
        try:
            group = [k for k in self._group if isinstance(k, int)]
            partners_group = list(dict.fromkeys(j for k in group for j in self._partners(k)))
            partners_active = [] if self._active_component is None else self._partners(self._active_component)
            partner._group[:] = partners_group if group else (partners_active if len(partners_active) > 1 else [])
            active = partners_active[0] if partners_active else -1
            partner._active_component = active if active >= 0 else None
            partner._active_roi = partner._active_pixel = None
            if partner._active_component is not None:
                partner._order.reveal(active)
                partner._scroll_to_current = True
            if partner._follow and not self._follow and self._active_component is not None:
                self._center_on(self._active_component)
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
        Each selected signal's trace with the second pipeline's signals on it (its pair, then its pieces), first
        pipeline first; a second-pipeline signal on no first-pipeline signal plots alone. One first-pipeline signal: a
        color per pipeline, each further piece darker; a group: a color per first-pipeline signal, the second
        pipeline's darker. A pixel average or drawn roi in the group plots as usual.
        """
        signals = [k for k in self._group if isinstance(k, int)]
        if not self._group and self._active_component is not None:
            signals = [self._active_component]
        if not self._show_traces or not signals or len(signals) != max(len(self._group), 1):
            super()._update_traces()
            return
        ## NOTE: before pairing (the first selection while loading) a signal plots alone; the single viewer's
        ## lines would compute roi averages, a pass over the whole movie for another pipeline's results
        if self.match is None or self.partner is None or self.partner.match is None:
            lines = [(f"{self.pipeline} signal {k} (z)", self._signal_trace(k), _PIPELINE_COLORS[0 if self._first else 1]) for k in signals]
            self._selected_signals = None
            self._traces.set("traces", lines, fit=True)
            self._set_trace_mode("selection")
            return
        first = self if self._first else self.partner
        second = first.partner
        if self._first:
            hosts, alone = signals, []
        else:
            hosts = list(dict.fromkeys(self._partners(j)[0] for j in signals if self._partners(j)))
            alone = [j for j in signals if not self._partners(j)]
        lines = []
        single = len(hosts) + len(alone) == 1
        for i, k in enumerate(hosts):
            base = GROUP_COLORS[i % len(GROUP_COLORS)]
            lines.append((f"{first.pipeline} signal {k} (z)", first._signal_trace(k), _PIPELINE_COLORS[0] if single else base))
            for n, j in enumerate(first.pieces[k]):
                rgb = _PIPELINE_COLORS[1] if single else tuple(c * _SECOND_SHADE for c in base)
                rgb = tuple(c * _SECOND_SHADE ** n for c in rgb)
                split = "" if j == first.match[k] else f", piece of {first.pipeline} {k}"
                lines.append((f"{second.pipeline} signal {j} (z{split})", second._signal_trace(j), rgb))
        for i, j in enumerate(alone):
            rgb = _PIPELINE_COLORS[1] if single else tuple(c * _SECOND_SHADE for c in GROUP_COLORS[(len(hosts) + i) % len(GROUP_COLORS)])
            lines.append((f"{second.pipeline} signal {j} (z)", second._signal_trace(j), rgb))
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
        if j >= 0:
            correlation = "" if np.isnan(self.correlation[k]) else f", trace r {self.correlation[k]:.2f}"
            pair = f"{self.partner.pipeline} signal {j}, similarity {self.similarity[k]:.2f}{correlation}"
        elif not self._first and self.host[k] >= 0:
            pair = f"no {self.partner.pipeline} match; a piece of {self.partner.pipeline} signal {int(self.host[k])} (similarity {self.similarity[k]:.2f})"
        else:
            pair = f"no {self.partner.pipeline} match (best similarity {self.similarity[k]:.2f})"
        pieces = [] if not self._first else [j for j in self.pieces[k] if j != self.match[k]]
        more = " more" if j >= 0 else ""
        split = f"; {len(pieces)}{more} {self.partner.pipeline} pieces: {', '.join(map(str, pieces))}" if pieces else ""
        return f"{self.pipeline}: {status}; {pair}{split}"

    def _draw_signal_tab(self):
        """A switch between the two pipelines' tables over the table it picks."""
        if not self._first:
            super()._draw_signal_tab()
            return
        for side, viewer in enumerate((self, self.partner)):
            if side:
                imgui.same_line()
            if imgui.radio_button(f"{viewer.pipeline}##table{side}", self._table_partner == bool(side)):
                self._table_partner = bool(side)
        tooltip("the Signals table of either pipeline; picking a row selects its pair in the other panel too")
        viewer = self.partner if self._table_partner else self
        if viewer._preset_rows:
            imgui.set_next_item_width(imgui.get_font_size() * 10)
            labels = {name: f"{name} ({int(rows.sum())})" for name, rows in viewer._preset_rows.items()}
            if imgui.begin_combo("show##preset", labels[viewer._preset]):
                for name in _PRESETS:
                    if imgui.selectable(labels[name], name == viewer._preset)[0]:
                        viewer._apply_preset(name)
                imgui.end_combo()
            tooltip(
                f"split: {self.pipeline} signals with two or more {self.partner.pipeline} signals on them, or those signals\n"
                f"low r: pairs whose traces correlate below {_MIN_CORRELATION}\n"
                "unpaired: signals that are no pair and no piece, most similar first\n"
                f"hotspots: signals in groups of centroids within {_RADIUS_HOTSPOT_PX:g} px holding {_MIN_SIGNALS_HOTSPOT} or more of one\n"
                "pipeline, largest group first (the paper's hotspots)"
            )
        if self._table_partner:
            self.partner._draw_signal_tab()
        else:
            super()._draw_signal_tab()

    def _apply_preset(self, name: str):
        """
        Keep the rows of the "show" choice ``name`` and sort them by its column (``_PRESETS``). A selection it hides
        moves to its first row.
        """
        self._preset = name
        self._order.keep = None if _PRESETS[name] is None else self._preset_rows[name]
        if _PRESETS[name] is not None:
            self._order.sort_by, self._order.ascending = _PRESETS[name]
        self._order.rebuild()
        self._scroll_to_current = True
        k = self._active_component
        if k is not None and self._order.keep is not None and not self._order.keep[k] and len(self._order.order):
            self._order.pos = 0
            ## NOTE: cleared first, or group_clear's highlight would find it hidden and put the table back on "all"
            self._active_component = None
            self.group_clear()
            self._select_component(self._order.current)

    def _step(self, delta: int):
        if self._table_partner:
            self.partner._step(delta)
        else:
            super()._step(delta)

    def _format_cell(self, name: str, item) -> str:
        if name in _INTEGER_COLUMNS and isinstance(item, int) and item not in self._rois:
            value = self._order.columns[name][item]
            return "" if np.isnan(value) else f"{int(value)}"
        return super()._format_cell(name, item)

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


def _match_traces(viewer: _PipelineVis, rule: str) -> np.ndarray:
    """
    (frames, signals) traces the paper correlates pairs on: the demixed traces for calcium; for voltage the spike band
    of masknmf's raw traces or of another pipeline's demixed traces (the miniALI adapter already turns a negative
    indicator's spikes positive, as the paper negates cell_traces).
    """
    results = viewer.demixing_results
    if rule == "calcium":
        return results.temporal_demixed.double().cpu().numpy()
    traces = (results.temporal_demixed_raw if viewer._is_masknmf_result else results.temporal_demixed).double().cpu().numpy()
    return compute_spike_band(traces)


def pair_viewers(a: _PipelineVis, b: _PipelineVis):
    """
    Pair ``a``'s and ``b``'s signals by the paper's rule for ``b``'s pipeline (``_TRACE_RULES``, :func:`match_centroids`
    for suite2p, :func:`match_footprints` otherwise) and find ``b``'s pieces of each ``a`` signal (:func:`find_pieces`).
    A pair takes ``a``'s id color in both, a piece its ``a`` signal's, any other signal is gray. Each Signals table gets
    "sim" (sorted ascending, the worst pairs first), "match", "r" (the pair's trace correlation, on the traces the rule
    checks or else the demixed traces), ``a``'s "pieces" (``b`` signals on it), ``b``'s "on" (its pair or the ``a``
    signal it is a piece of) and "spot" (its hotspot, :func:`find_hotspots`), and the "show" choices of ``_PRESETS``.
    Both pipelines' shifts share the shift panel, ``b``'s darker.
    """
    pipeline_b = getattr(b.demixing_results, "pipeline", "masknmf")
    rule = _TRACE_RULES.get(pipeline_b, "centroid" if pipeline_b == "suite2p" else "footprint")
    spatial_a, spatial_b = a._ac_array.spatial_demixed, b._ac_array.spatial_demixed
    cosine = footprint_cosine(spatial_a, spatial_b)  ## (signals_a, signals_b)
    correlation, num_before = np.zeros(0), None
    if rule in ("calcium", "voltage"):
        rows, cols, correlation, num_before = match_components(cosine, _match_traces(a, rule), _match_traces(b, rule), a._min_similarity)
    elif rule == "centroid":
        rows, cols = match_centroids(spatial_a, spatial_b, width=int(a.demixing_results.shape[2]))
    else:
        rows, cols = match_footprints(cosine, a._min_similarity)
    if rule not in ("calcium", "voltage"):
        correlation = correlate_columns(
            a.demixing_results.temporal_demixed[:, torch.as_tensor(rows)].double().cpu().numpy(),
            b.demixing_results.temporal_demixed[:, torch.as_tensor(cols)].double().cpu().numpy(),
        )
    a.match, b.match = np.full(cosine.shape[0], -1, np.int64), np.full(cosine.shape[1], -1, np.int64)
    a.match[rows], b.match[cols] = cols, rows
    a.similarity, b.similarity = cosine.max(axis=1, initial=0.0), cosine.max(axis=0, initial=0.0)
    a.similarity[rows] = b.similarity[cols] = cosine[rows, cols]
    a.correlation, b.correlation = np.full(cosine.shape[0], np.nan), np.full(cosine.shape[1], np.nan)
    a.correlation[rows] = b.correlation[cols] = correlation
    a.pieces, b.host = find_pieces(cosine, a.match, b.match)
    width = int(a.demixing_results.shape[2])
    a.hotspot, b.hotspot = find_hotspots(
        compute_centroids(spatial_a, width, _FRACTION_OF_PEAK_CENTROID), compute_centroids(spatial_b, width)
    )
    num_pieces = np.array([len(pieces) for pieces in a.pieces], np.float64)
    palette = np.array([a._footprints.color(k) for k in range(len(a._footprints))], np.float32).reshape(-1, 3)
    for viewer, own in ((a, a.match), (b, b.host)):
        colors = np.tile(np.asarray(_UNMATCHED_COLOR, np.float32), (len(own), 1))
        paired = own >= 0
        colors[paired] = palette[paired] if viewer is a else palette[own[paired]]
        viewer._pair_colors = colors
        if viewer._color_by == "signal id":
            viewer._footprints.colors = colors
        names = ["sim", "match", "r", "pieces" if viewer is a else "on", "spot"]
        columns = [
            viewer.similarity,
            np.where(viewer.match >= 0, viewer.match, np.nan),
            viewer.correlation,
            num_pieces if viewer is a else np.where(b.host >= 0, b.host, np.nan),
            np.where(viewer.hotspot >= 0, viewer.hotspot, np.nan),
        ]
        viewer.add_cell_stats(CellStats(tuple(names), np.column_stack(columns)))
        with np.errstate(invalid="ignore"):
            low_r = viewer.correlation < _MIN_CORRELATION
        viewer._preset_rows = {
            "all": np.ones(len(own), bool),
            "split": num_pieces >= 2 if viewer is a else (b.host >= 0) & (num_pieces[np.maximum(b.host, 0)] >= 2),
            "low r": low_r,
            "unpaired": (a.match < 0) & (num_pieces == 0) if viewer is a else b.host < 0,
            "hotspots": viewer.hotspot >= 0,
        }
        viewer._apply_preset(viewer._preset)
        SingleSessionDemixingVis._sync_highlight(viewer)
    shifts = [
        (f"{viewer.pipeline} {label}", trace, tuple(c * (_SECOND_SHADE if side else 1.0) for c in rgb))
        for side, viewer in enumerate((a, b))
        for label, trace, rgb in viewer._shift_lines or []
    ]
    if "shift (px)" in a._traces.panels:
        a._traces.set("shift (px)", shifts)
    rules = {
        "calcium": f"footprint similarity >= {a._min_similarity}, then demixed traces r >= {_MIN_CORRELATION} ({num_before} before)",
        "voltage": f"footprint similarity >= {a._min_similarity}, then spike bands r >= {_MIN_CORRELATION} ({num_before} before)",
        "centroid": f"centroids within {_DISTANCE_MATCH_MAX_PX} px",
        "footprint": f"footprint similarity >= {a._min_similarity}",
    }
    num_split = sum(len(pieces) > 1 for pieces in a.pieces)
    display(
        f"{int((a.match >= 0).sum())} pairs ({rules[rule]}): {len(a.match)} {a.pipeline} and {len(b.match)} {b.pipeline} signals; "
        f"{num_split} {a.pipeline} signals with more than one {b.pipeline} piece (similarity >= {_MIN_COSINE_PIECE}); "
        f"{int(a.hotspot.max(initial=-1)) + 1} hotspots"
    )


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

    The signals are paired one to one by the masknmf paper's rule for the second pipeline (:func:`pair_viewers`):
    CNMF-E, minian, miniALI and ALI by footprint similarity and then trace correlation, suite2p by centroid, others by
    footprint similarity. An unpaired second-pipeline signal whose most similar first-pipeline signal is at least 0.3
    similar is a piece of it, so a split source shows as one signal and its pieces. Clicking a signal in either panel,
    or picking a row in either pipeline's Signals table (the switch on top of the tab), selects its pair and pieces in
    the other panel, and the trace plot shows them, the first pipeline's first, each as its median-subtracted trace
    over its standard deviation (pipelines' trace units differ). A pair takes the first pipeline's id color in both
    panels, a piece its first-pipeline signal's, any other signal is gray. Each Signals table gets "sim" (similarity to
    the paired signal, or to the most similar one when unpaired), sorted ascending so the worst pairs come first,
    "match" (the paired signal's id), "r" (trace correlation of the pair), the first pipeline's "pieces" (the second's
    signals on it), the second pipeline's "on" (its pair, or the signal it is a piece of) and "spot" (its hotspot: centroids
    of both within 10 px, the paper's ``find_clusters``). "show" over the table keeps the split signals, the pairs with
    low r, the unpaired signals or the hotspots. The panels pan and zoom together and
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
        Footprints less similar than this are not paired (the paper's 0.5); unused for suite2p, paired by centroid.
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
