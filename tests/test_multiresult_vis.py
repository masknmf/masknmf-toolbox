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
    from masknmf.visualization.multiresult_vis import match_footprints

    a = sparse_footprints([(4, 5), (10, 13), (8, 9)])
    b = sparse_footprints([(10, 13), (4, 6), (12, 3)], weight=-3.0)
    match_a, match_b, similarity_a, similarity_b = match_footprints(a, b, min_similarity=0.5)
    assert match_a.tolist() == [1, 0, -1]
    assert match_b.tolist() == [1, 0, -1]
    assert similarity_a[1] == pytest.approx(1.0) and similarity_a[0] == pytest.approx(0.8)
    assert 0 < similarity_a[2] < 0.5 and similarity_b[2] == 0.0


def test_footprints_over_other_fields_of_view_do_not_pair():
    from masknmf.visualization.multiresult_vis import match_footprints

    with pytest.raises(ValueError, match="fields of view differ"):
        match_footprints(sparse_footprints([(4, 5)]), torch.sparse_coo_tensor(size=(10, 1)))


@pytest.fixture
def viewer(tmp_path):
    from rendercanvas.offscreen import RenderCanvas

    import masknmf

    write_suite2p_plane(tmp_path / "a" / "plane0", [(4, 5), (10, 13)], seed=1)
    write_suite2p_plane(tmp_path / "b" / "plane0", [(10, 13), (4, 5), (12, 3)], seed=2)
    viewer = masknmf.MultiResultDemixingVis(
        [tmp_path / "a" / "plane0", tmp_path / "b" / "plane0"],
        canvases=[RenderCanvas(size=(1200, 800), pixel_ratio=1) for _ in range(2)],
    )
    viewer.show()
    # NOTE: no close(): fastplotlib 0.7's Figure.close reads _recording, which only a recording sets
    return viewer


def labels(vis) -> list[str]:
    return [label for label, _trace, _rgb in vis.traces._lines["traces"]]


def test_a_selection_in_either_viewer_selects_and_plots_its_pair(viewer):
    a, b = viewer.viewers
    assert (a.pipeline, b.pipeline) == ("suite2p 1", "suite2p 2")
    assert a.match.tolist() == [1, 0] and b.match.tolist() == [1, 0, -1]
    a.group_clear()
    a._select_component(1)
    assert b._active_component == 0
    pair = ["suite2p 1 signal 1", "suite2p 2 signal 0"]
    assert labels(a) == labels(b) == pair
    b.group_clear()
    b._select_component(2)
    assert a._active_component is None
    assert labels(b) == ["suite2p 2 signal 2"]
    assert "no suite2p 1 match" in b._selection_status()


def test_a_group_plots_every_pair_first_pipeline_first(viewer):
    a, b = viewer.viewers
    a.group_clear()
    a._select_component(0)
    a.group_add(1)
    assert sorted(b._group) == [0, 1]
    assert labels(a) == labels(b) == ["suite2p 1 signal 0", "suite2p 2 signal 1", "suite2p 1 signal 1", "suite2p 2 signal 0"]


def test_pairs_share_a_color_and_the_tables_get_sim_and_match(viewer):
    a, b = viewer.viewers
    assert np.allclose(a._footprints.color(0), b._footprints.color(1))
    assert np.allclose(b._footprints.color(2), 0.45)
    assert b._order.sort_by == "sim"
    assert np.isnan(b._order.columns["match"][2]) and b._order.columns["match"][0] == 1


def test_time_and_pan_follow_the_other_viewer(viewer):
    a, b = viewer.viewers
    a.reference_index.set({"time": 2.0})
    assert b.reference_index["time"] == 2.0
    camera_b = b.figure[next(iter(b._panels))].camera
    assert camera_b in a.figure[next(iter(a._panels))].controller.cameras
    for vis in viewer.viewers:
        for _ in range(2):
            vis.figure.canvas.draw()
