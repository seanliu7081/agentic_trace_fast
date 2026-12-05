"""Exact parity at the public checker entry point, including cache invalidation and degeneracies."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import ndimage

from atrace.perception import FREE, OCC, UNKNOWN, ObjectModel, SceneMap
from atrace.v3_trace import _BoxChecker, _V3Transit
from atrace.v3_turbo_gpu_near import GPUNearField
from atrace.v3_turbo_planning import DeviceESDF
from traceplan.contract import SceneSnapshot
from traceplan.scene import device_snapshot, field_grid, grid_field

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICE = "cuda:0"


def test_edt_bit_exact_and_lazy_grids():
    from traceplan.gpu_edt import edt_tensor
    rng = np.random.default_rng(31)
    for density in (0., .002, .5, 1.):
        mask = rng.random((37, 45, 23)) < density
        got = edt_tensor(torch.as_tensor(mask, device=DEVICE), .013, empty=not mask.any())
        expected = (ndimage.distance_transform_edt(~mask) * .013).astype(np.float32)
        np.testing.assert_array_equal(got.cpu().numpy(), expected)
    g = mask & (rng.random(mask.shape) < .025)
    snap = SceneSnapshot(0, np.zeros(3), .01, g, g, g.astype(int), g.astype(int), None, {})
    view = device_snapshot(snap, torch.device(DEVICE))
    for beta in (0., .025):
        field = grid_field(view, {}, beta, DEVICE)
        device_grid = field_grid(view, {}, beta, tensor=True)
        assert device_grid.is_cuda and device_grid.data_ptr() == field.g.data_ptr()
        assert not any(k[-1]=="numpy" and beta in k for k in view._trace_cache)
        np.testing.assert_array_equal(field_grid(view, {}, beta), device_grid.cpu().numpy())


def test_box_snapshot_persists_and_invalidates(monkeypatch):
    grid = np.zeros((8, 8, 8), bool)
    snap = SceneSnapshot(4, np.zeros(3), .01, grid, grid, grid.astype(int), grid.astype(int), None, {})
    monkeypatch.setattr("atrace.v3_trace.build_snapshot", lambda *a, **kw: snap)
    tm = object.__new__(_V3Transit)
    tm.h = SimpleNamespace(checker=SimpleNamespace(boxes=[(np.zeros(3),np.ones(3)*.02)]),
                           scene=SimpleNamespace(index=lambda p: np.floor(p/.01).astype(int)),
                           motion_v3=SimpleNamespace(box_revision=3), turbo_parts={"gpu_trace"})
    first = tm._snapshot("straight")
    first._trace_cache = {"sentinel": 0}
    assert tm._snapshot("trace") is first and tm._snapshot("valid")._trace_cache is first._trace_cache
    tm.h.motion_v3.box_revision += 1
    assert tm._snapshot("valid") is not first
    previous = tm._snapshot("trace")
    snap.version += 1
    assert tm._snapshot("trace") is not previous


def test_gpu_checker_filters_boundaries_and_batch_sizes():
    rng = np.random.default_rng(38)
    scene = SceneMap([-.27,-.15,-.10], [.35,.3,.36], .013, table_z=-.025)
    scene.state.fill(FREE)
    scene.state[6:19, 10:16, 3:17] = OCC
    scene.inferred[8:12,17:22,4:18] = True
    scene.label[6:13,10:16,3:17] = 2
    scene.state[27:39,2:32,8:] = UNKNOWN
    scene.shadow[28:31,2:18,8:] = 2
    occupied = np.argwhere(scene.state == OCC)
    scene.cloud = scene.lo + (occupied[::3]+rng.random(occupied[::3].shape)) * scene.res
    model = ObjectModel(2, "surface", "", "", -.05, voxel_labels=True)
    model.points = scene.cloud[:11]
    scene._touch()
    rm = SimpleNamespace(points=SimpleNamespace(group=np.zeros(0), radius=np.zeros(0)))
    checker = _BoxChecker(rm, scene, {2:model})
    checker.boxes = [(np.array([-.08,-.06,.023]),np.array([.09,.1,.17]))]
    box = [np.array([-.08,-.09]), np.array([.055,.12]), .15]
    free = [(scene.cloud[7:29], .022, True), (scene.cloud[40:47], .037, False)]
    x = rng.uniform(scene.lo-.019, scene.hi+.019,(16384,3))
    faces = scene.lo + rng.integers(-1,np.array(scene.shape)+2,(1400,3))*scene.res
    x[:4200] = np.vstack([faces, np.nextafter(faces, -np.inf), np.nextafter(faces, np.inf)])
    x[4200:4210] = scene.cloud[:10]
    options = [((), None, None, True), ((2,), None, None, False), ((), box, free, False), ((2,),box,free,True)]
    device_esdf, backend = DeviceESDF(DEVICE), GPUNearField(DEVICE)
    for ex, ign, frees, unknown in options:
        checker.free_near = frees
        checker.near.gpu = scene.device_esdf = None
        reference = checker.point_clearance(x, ex, ign, unknown=unknown)
        near_reference = checker.near.distance(x, ex, ign, free_near=frees, unknown=unknown)
        expected_full = checker.near._structs(ex,ign,frees,unknown)[4]
        expected_centers = checker.near._structs(ex,ign,frees,unknown)[2]
        scene.device_esdf, checker.near.gpu = device_esdf, backend
        for n in (1,37,512,5120,16384):
            got = checker.point_clearance(x[:n], ex, ign, unknown=unknown)
            np.testing.assert_allclose(got, reference[:n], rtol=0, atol=1e-13)
            near_got = checker.near.distance(x[:n], ex, ign, free_near=frees, unknown=unknown)
            np.testing.assert_allclose(near_got, near_reference[:n], rtol=0, atol=1e-13)
        geom = backend._geometry(checker.near,scene,ex,ign,frees,unknown)
        np.testing.assert_array_equal(geom.full.cpu().numpy(), expected_full)
        np.testing.assert_array_equal(geom.ordered_centers.cpu().numpy(), expected_centers)


def test_sixth_neighbour_tie_with_unequal_cube_distances():
    # Seven centres at five voxels: axial and 3-4-5 offsets have different
    # cube gaps. A SciPy leaf's tie selection depends on the original order.
    res = 1/128
    scene = SceneMap(np.zeros(3), np.full(3,22*res), res)
    scene.state.fill(FREE)
    ijk = np.array([9,9,9])
    offsets = np.array([[-5,0,0], [0,-5,0], [0,0,-5], [0,0,5], [0,5,0], [5,0,0], [3,4,0]])
    scene.state[tuple((ijk+offsets).T)] = OCC
    scene._touch()
    query = (ijk + .5)*res
    pts = np.vstack([query, np.nextafter(query,np.inf), np.nextafter(query,-np.inf), query+[1e-14,0.,0.]])
    rm = SimpleNamespace(points=SimpleNamespace(group=np.zeros(0), radius=np.zeros(0)))
    checker = _BoxChecker(rm, scene, {})
    expected = checker.point_clearance(pts, unknown=False)
    scene.device_esdf = DeviceESDF(DEVICE)
    checker.near.gpu = GPUNearField(DEVICE)
    np.testing.assert_allclose(checker.point_clearance(pts, unknown=False),expected,rtol=0,atol=1e-13)
    assert checker.near.gpu.tie_rows > 0


@pytest.mark.parametrize("backend", ["cpu", "gpu_esdf", "gpu_trace"])
def test_rebuild_map_keeps_gpu_checker_bound_to_new_geometry(backend):
    from copy import copy
    from atrace.harness import Harness

    old = SceneMap(np.zeros(3), np.full(3, .20), table_z=0.)
    a, b = np.array([3, 3, 5]), np.array([15, 3, 5])
    old.state[tuple(a)] = OCC
    old._touch()
    rm = SimpleNamespace(points=SimpleNamespace(group=np.zeros(0), radius=np.zeros(0)))
    h = object.__new__(Harness)
    h.scene, h.checker, h.objects = old, _BoxChecker(rm, old, {}), {}
    h.table_z = h.visual_table_z = 0.
    h.program, h.recorder, h.held = None, None, None
    h.ucs_r1, h.swept, h.timing = False, [], {}
    h.carve_robot = lambda: None
    if backend != "cpu":
        old.device_esdf = DeviceESDF(DEVICE, gpu_transform=backend == "gpu_trace")
    if backend == "gpu_trace":
        h.checker.near.gpu = GPUNearField(DEVICE)
    points = old.lo + (np.stack((a, b)) + .5) * old.res
    before = h.checker.point_clearance(points, unknown=False)
    h.rebuild_map([])
    assert h.scene is h.checker.scene and h.scene is not old
    assert h.scene.device_esdf is (old.device_esdf if backend == "gpu_trace" else None)
    h.scene.state[tuple(b)] = OCC
    h.scene._touch()
    after = h.checker.point_clearance(points, unknown=False)
    native = copy(h.scene)
    native.device_esdf, native._cache = None, {}
    oracle = _BoxChecker(rm, native, {})
    np.testing.assert_array_equal(after, oracle.point_clearance(points, unknown=False))
    assert before[0] == after[1] == 0 and before[1] > 0 and after[0] > 0
