"""Two pipelines' results open side by side: signals pair by footprint, and time, selection and traces follow each other."""

import numpy as np
import pytest
import torch

FRAMES, HEIGHT, WIDTH = 40, 16, 20


def sparse_footprints(centers, weight: float = 1.0) -> torch.Tensor:
    """(pixels, signals) 5x5 square footprints at ``centers``, each pixel ``weight``."""
    rows, cols = [], []
    for k, (y0, x0) in enumerate(centers):
        yy, xx = np.mgrid[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3]
        rows.append(yy.ravel() * WIDTH + xx.ravel())
        cols.append(np.full(yy.size, k))
    indices = torch.as_tensor(np.stack([np.concatenate(rows), np.concatenate(cols)]))
    return torch.sparse_coo_tensor(indices, torch.full((indices.shape[1],), weight), (HEIGHT * WIDTH, len(centers)))


def write_suite2p_plane(folder, centers, seed: int) -> None:
    """A suite2p plane folder with a 5x5 roi at each of ``centers`` and a data.bin movie."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    stat = []
    for y0, x0 in centers:
        yy, xx = np.mgrid[y0 - 2 : y0 + 3, x0 - 2 : x0 + 3]
        stat.append({"ypix": yy.ravel(), "xpix": xx.ravel(), "lam": np.ones(yy.size, np.float32) / yy.size,
                     "overlap": np.zeros(yy.size, bool), "npix": yy.size})
    np.save(folder / "stat.npy", np.array(stat, dtype=object), allow_pickle=True)
    np.save(folder / "F.npy", rng.random((len(centers), FRAMES)).astype(np.float32) * 100)
    np.save(folder / "Fneu.npy", rng.random((len(centers), FRAMES)).astype(np.float32) * 10)
    ops = {"Ly": HEIGHT, "Lx": WIDTH, "nframes": FRAMES, "fs": 10.0, "neucoeff": 0.7,
           "yoff": np.zeros(FRAMES, np.float32), "xoff": np.zeros(FRAMES, np.float32)}
    np.save(folder / "ops.npy", ops, allow_pickle=True)
    (np.random.default_rng(0).random((FRAMES, HEIGHT, WIDTH)) * 1000).astype(np.int16).tofile(folder / "data.bin")


def test_footprints_pair_one_to_one_whatever_their_order_scale_or_sign():
    from masknmf.visualization.multiresult_vis import footprint_cosine, match_footprints

    a = sparse_footprints([(4, 5), (10, 13), (8, 9)])
    b = sparse_footprints([(10, 13), (4, 6), (12, 3)], weight=-3.0)
    cosine = footprint_cosine(a, b)
    rows, cols = match_footprints(cosine, min_cosine=0.5)
    assert sorted(zip(rows.tolist(), cols.tolist())) == [(0, 1), (1, 0)]
    assert cosine[1, 0] == pytest.approx(1.0) and cosine[0, 1] == pytest.approx(0.8)
    assert 0 < cosine[2].max() < 0.5 and cosine[:, 2].max() == 0.0


def test_footprints_over_other_fields_of_view_do_not_pair():
    from masknmf.visualization.multiresult_vis import footprint_cosine

    with pytest.raises(ValueError, match="fields of view differ"):
        footprint_cosine(sparse_footprints([(4, 5)]), torch.sparse_coo_tensor(size=(10, 1)))


def open_suite2p_pair(tmp_path, centers_a, centers_b):
    """Two suite2p planes with rois at ``centers_a`` and ``centers_b`` in a MultiResultDemixingVis, shown offscreen."""
    from rendercanvas.offscreen import RenderCanvas

    import masknmf

    write_suite2p_plane(tmp_path / "a" / "plane0", centers_a, seed=1)
    write_suite2p_plane(tmp_path / "b" / "plane0", centers_b, seed=2)
    viewer = masknmf.MultiResultDemixingVis(
        [tmp_path / "a" / "plane0", tmp_path / "b" / "plane0"],
        canvas=RenderCanvas(size=(1400, 900), pixel_ratio=1),
    )
    viewer.show()
    # NOTE: no close(): fastplotlib 0.7's Figure.close reads _recording, which only a recording sets
    return viewer


@pytest.fixture
def viewer(tmp_path):
    return open_suite2p_pair(tmp_path, [(4, 5), (10, 13)], [(10, 13), (4, 5), (12, 3)])


def labels(vis) -> list[str]:
    return [label for label, _trace, _rgb in vis.traces._lines["traces"]]


def test_a_selection_in_either_viewer_selects_and_plots_its_pair(viewer):
    a, b = viewer.viewers
    assert (a.pipeline, b.pipeline) == ("suite2p 1", "suite2p 2")
    assert a.match.tolist() == [1, 0] and b.match.tolist() == [1, 0, -1]
    a.group_clear()
    a._select_component(1)
    assert b._active_component == 0
    pair = ["suite2p 1 signal 1 (z)", "suite2p 2 signal 0 (z)"]
    assert labels(a) == labels(b) == pair
    b.group_clear()
    b._select_component(2)
    assert a._active_component is None
    assert labels(b) == ["suite2p 2 signal 2 (z)"]
    assert "no suite2p 1 match" in b._selection_status()


def test_following_a_selection_gives_both_panels_one_view(viewer):
    a, b = viewer.viewers
    a._toggle_follow()
    positions = []
    for vis, k in ((a, 1), (b, 2)):  # a pair at (10, 13), then b's signal at (12, 3), which has no pair
        vis.group_clear()
        vis._select_component(k)
        states = [v._fov_subplot.camera.get_state() for v in (a, b)]
        np.testing.assert_allclose(states[0]["position"], states[1]["position"])
        assert (states[0]["width"], states[0]["height"]) == (states[1]["width"], states[1]["height"])
        positions.append(states[0]["position"])
    assert not np.allclose(positions[0], positions[1])


def test_a_group_plots_every_pair_first_pipeline_first(viewer):
    a, b = viewer.viewers
    a.group_clear()
    a._select_component(0)
    a.group_add(1)
    assert sorted(b._group) == [0, 1]
    assert labels(a) == labels(b) == ["suite2p 1 signal 0 (z)", "suite2p 2 signal 1 (z)", "suite2p 1 signal 1 (z)", "suite2p 2 signal 0 (z)"]


def test_pairs_share_a_color_and_the_tables_get_sim_and_match(viewer):
    a, b = viewer.viewers
    assert np.allclose(a._footprints.color(0), b._footprints.color(1))
    assert np.allclose(b._footprints.color(2), 0.45)
    assert b._order.sort_by == "sim"
    assert np.isnan(b._order.columns["match"][2]) and b._order.columns["match"][0] == 1


def test_one_figure_holds_a_panel_per_pipeline_and_one_trace_plot(viewer):
    a, b = viewer.viewers
    assert a.figure is b.figure and a.traces is b.traces
    assert list(a._panels) == ["1"] and list(b._panels) == ["2"]
    assert a._panels["1"].current.startswith("suite2p 1 ") and b._panels["2"].current.startswith("suite2p 2 ")
    assert a.figure["2"].camera in a.figure["1"].controller.cameras
    a._set_source("2", "suite2p 2 signals")
    assert b._panels["2"].current == "suite2p 2 signals"
    for _ in range(2):
        a.figure.canvas.draw()


def test_the_overlay_settings_and_color_by_reach_the_second_panel(viewer):
    a, b = viewer.viewers
    a._show_contours, a._mask_opacity = True, 0.2
    a._color_by = "sim"
    a._share_overlay()
    assert b._show_contours and b._mask_opacity == 0.2 and b._color_by == "sim"
    a._color_by = "signal id"
    a._share_overlay()
    assert b._footprints.colors is b._pair_colors


def test_the_signals_tab_steps_through_either_table(viewer):
    a, b = viewer.viewers
    a._table_partner = True
    b._order.pos = 0
    a._step(1)
    assert b._active_component == b._order.current


def test_a_caiman_result_without_a_movie_gets_the_first_results_registered_movie(tmp_path):
    from masknmf.visualization.multiresult_vis import open_pair
    from test_adapter_sources import write_caiman_file, write_giant_matlab_run

    write_giant_matlab_run(tmp_path / "giant")
    write_caiman_file(tmp_path / "caiman.hdf5", with_ring_model=True)
    first, second = open_pair([tmp_path / "giant", tmp_path / "caiman.hdf5"], raws=[None, None])
    assert second.registered is first.registered and second.results.raw_residual_array is not None


def test_results_of_another_shape_are_placed_on_the_first_by_the_alignment(tmp_path):
    from masknmf.demixing._adapters import Alignment, AlignedResults
    from masknmf.visualization.multiresult_vis import open_pair

    write_suite2p_plane(tmp_path / "a" / "plane0", [(4, 5), (10, 13)], seed=1)
    second = tmp_path / "b" / "plane0"
    write_suite2p_plane(second, [(6, 8), (12, 16)], seed=2)
    for name in ("F.npy", "Fneu.npy"):
        np.save(second / name, np.load(second / name)[:, 3:])  ## 3 frames short
    ops = np.load(second / "ops.npy", allow_pickle=True).item()
    np.save(second / "ops.npy", {**ops, "nframes": FRAMES - 3, "yoff": ops["yoff"][3:], "xoff": ops["xoff"][3:]}, allow_pickle=True)
    (second / "data.bin").unlink()
    first, placed = open_pair([tmp_path / "a" / "plane0", second], raws=[None, None], alignment=Alignment(3, 2, 3))
    assert isinstance(placed.results, AlignedResults) and placed.results.shape == first.results.shape
    footprints = placed.results.spatial_demixed.to_dense().numpy().T.reshape(-1, HEIGHT, WIDTH)
    assert [tuple(np.argwhere(f > 0).mean(0)) for f in footprints] == [(4.0, 5.0), (10.0, 13.0)]
    assert not placed.results.temporal_demixed[:3].any()


def test_match_and_on_cells_show_signal_ids(viewer):
    a, b = viewer.viewers
    assert [b._format_cell("match", j) for j in range(3)] == ["1", "0", ""]
    assert [b._format_cell("on", j) for j in range(3)] == ["1", "0", ""]
    assert a._format_cell("sim", 0) == f"{a.similarity[0]:.3g}"
    b._order.columns["match"] = np.array([1041.0, 0.0, np.nan])
    assert b._format_cell("match", 0) == "1041"


def test_the_signals_tab_draws_the_picked_table_under_one_switch(viewer, monkeypatch):
    import masknmf.visualization.demixing_vis as demixing_vis

    a, b = viewer.viewers
    drawn = []
    draw_roi_table = demixing_vis.draw_roi_table
    monkeypatch.setattr(demixing_vis, "draw_roi_table", lambda order, *args, **kwargs: drawn.append(order) or draw_roi_table(order, *args, **kwargs))
    ## NOTE: the Curation tab is the one open on the first frame, so it draws the Signals tab here
    monkeypatch.setattr(a, "_draw_roi_tools", a._draw_signal_tab)
    for table_partner, order in ((False, a._order), (True, b._order)):
        a._table_partner = table_partner
        drawn.clear()
        a.figure.canvas.draw()
        assert drawn and all(o is order for o in drawn)


def test_hotspots_are_centroids_of_both_linked_within_10_px_with_3_of_one_pipeline():
    from masknmf.visualization.multiresult_vis import find_hotspots

    centroids_a = np.array([[0.0, 0.0], [50.0, 50.0], [100.0, 100.0], [100.0, 108.0], [100.0, 116.0]])
    centroids_b = np.array([[0.0, 9.0], [0.0, 18.0], [0.0, 27.0], [50.0, 55.0], [200.0, 200.0]])
    hotspot_a, hotspot_b = find_hotspots(centroids_a, centroids_b)
    ## the chain at row 0 holds 3 b signals and 4 in all, the one at row 100 3 a signals; the pair at 50 is too few
    assert hotspot_a.tolist() == [0, -1, 1, 1, 1]
    assert hotspot_b.tolist() == [0, 0, 0, -1, -1]


def test_the_show_choices_keep_split_low_r_unpaired_and_hotspot_rows(tmp_path):
    ## b 3 sits 2 px beside b 1 on a 0: unpaired, a piece of a 0; b 2 is near nothing it overlaps
    viewer = open_suite2p_pair(tmp_path, [(4, 5), (10, 13)], [(10, 13), (4, 5), (12, 3), (4, 7)])
    a, b = viewer.viewers
    assert a.pieces == [[1, 3], [0]] and b.host.tolist() == [1, 0, -1, 0]
    assert [a._format_cell("pieces", k) for k in range(2)] == ["2", "1"]
    assert np.isfinite(a._order.columns["r"]).all()
    rows = lambda vis, name: np.flatnonzero(vis._preset_rows[name]).tolist()
    assert rows(a, "split") == [0] and rows(b, "split") == [1, 3]
    assert rows(a, "unpaired") == [] and rows(b, "unpaired") == [2]
    assert rows(a, "low r") == np.flatnonzero(a.correlation < 0.5).tolist()
    assert rows(a, "hotspots") == [0, 1] and rows(b, "hotspots") == [0, 1, 2, 3]
    b._apply_preset("unpaired")
    assert b._order.order.tolist() == [2] and b._order.sort_by == "sim"
    b._apply_preset("all")
    assert sorted(b._order.order.tolist()) == [0, 1, 2, 3]
    a._table_partner = True
    a.figure.canvas.draw()


def test_a_selection_the_show_choice_hides_puts_the_table_back_on_all(tmp_path):
    viewer = open_suite2p_pair(tmp_path, [(4, 5), (10, 13)], [(10, 13), (4, 5), (12, 3), (4, 7)])
    a, b = viewer.viewers
    a._apply_preset("split")
    a.group_clear()
    a._select_component(1)
    assert a._preset == "all" and a._order.current == 1
    b._apply_preset("unpaired")
    a._select_component(0)
    assert b._preset == "all" and b._order.current == b._active_component == 1
    b._apply_preset("unpaired")
    assert b._active_component == b._order.current == 2


def test_the_status_counts_pieces_beside_a_pair_as_more(tmp_path):
    viewer = open_suite2p_pair(tmp_path, [(4, 5), (10, 13)], [(10, 13), (4, 5), (12, 3), (4, 7)])
    a, _b = viewer.viewers
    a.group_clear()
    a._select_component(0)
    assert "1 more suite2p 2 pieces: 3" in a._selection_status()
    a.match[0] = -1
    assert "; 2 suite2p 2 pieces: 1, 3" in a._selection_status()
