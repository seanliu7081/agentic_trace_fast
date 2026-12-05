from copy import copy
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from atrace.perception import NearField
from atrace.v3_turbo_near import _MAX_FIELDS


def test_large_exact_queries_match_filtered_scene_and_remain_local():
    rng = np.random.default_rng(721901)
    origin, res = np.zeros(3), .01
    shape = (40, 40, 40)
    scene = SimpleNamespace(lo=origin, index=lambda x: np.floor((x-origin)/res).astype(int),
                            inside=lambda i: np.all((i >= 0) & (i < np.asarray(shape)), axis=1))
    near = NearField(lambda: scene, {})
    cloud = rng.uniform(.05, .35, (1300, 3))
    cc = (rng.integers(5, 34, (300, 3)) + .5) * res

    def structure(pts, cubes, filled):
        full = np.zeros(shape, bool)
        full[18:21, 18:21, 18:21] = filled
        return cKDTree(pts), cKDTree(cubes), cubes, res, full

    structures = [structure(cloud, cc, True), structure(cloud[:500], cc[:100], False),
                  structure(cloud[500:], cc[100:], False)]
    near._structs = lambda ex, box, free, unknown: structures[0 if unknown else 1 if ex or free else 2]
    near.query_workers = 4
    outer = rng.integers(12, 25, (450, 3))
    pixels = (.5 + outer[rng.integers(0, len(outer), 20000)]) * res
    pixels[::2] += rng.uniform(-.004, .004, pixels[::2].shape)
    # Include exact face/corner/tie positions for the baseline six-centre rule.
    pixels[1::10] = np.floor(pixels[1::10] / res) * res
    expected = []
    cases = [({}, pixels), (dict(unknown=False, exclude=(1,)), pixels),
             (dict(unknown=False), pixels), (dict(unknown=False, free_near=[(cloud[:1], .004, True)]), pixels)]
    for kw, p in cases:
        expected.append(near.distance(p, **kw))
    near.use_cell_candidates = True
    np.testing.assert_array_equal(near.distance(pixels[:256]), expected[0][:256])
    assert not hasattr(near, "_cell_fields")
    for (kw, p), actual in zip(cases, expected):
        np.testing.assert_array_equal(near.distance(p, **kw), actual)
        assert len(near._cell_fields[1]) <= _MAX_FIELDS
    copied = copy(near)
    np.testing.assert_array_equal(copied.distance(pixels, **cases[-1][0]), expected[-1])
    assert copied._cell_fields[1] is not near._cell_fields[1]


def test_upper_bound_roundoff_preserves_scipy_result():
    rng = np.random.default_rng(124)
    lo, res = np.zeros(3), .01
    shape = (60, 60, 60)
    center = np.array([.3, .3, .3])
    full = np.zeros(shape, bool)
    cloud = np.vstack([center, rng.uniform(.51, .59, (301, 3))])
    cubes = rng.uniform(.45, .59, (125, 3))
    structure = cKDTree(cloud), cKDTree(cubes), cubes, res, full
    scene = SimpleNamespace(lo=lo, index=lambda p: np.floor(p/res).astype(int),
                            inside=lambda i: np.all((i >= 0) & (i < np.array(shape)), axis=1))
    near = NearField(lambda: scene, {})
    near._structs = lambda *args: structure
    near.query_workers = 4
    dirs = rng.normal(size=(7500, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    pts = np.vstack([center + dirs*h for h in (.08, np.nextafter(.08, 0.), np.nextafter(.08, 1.))])
    old = near.distance(pts)
    near.use_cell_candidates = True
    np.testing.assert_array_equal(near.distance(pts), old)
    assert len(near._cell_fields[1]) == 1
