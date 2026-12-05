from types import SimpleNamespace

import numpy as np

from atrace.v3_turbo_kinematics import CollisionSamples


def test_collision_sample_coordinates_are_bit_identical():
    rng = np.random.default_rng(77)
    counts = (0, 1, 127, 513, 63)
    local = [rng.normal(size=(count, 3)) for count in counts]
    groups = rng.integers(0, 3, size=sum(counts))
    samples = CollisionSamples(SimpleNamespace(local=local, group=groups))
    for n in (1, 8, 64, 128):
        R = rng.normal(size=(n, len(counts), 3, 3))
        p = rng.normal(size=(n, len(counts), 3))
        expected = np.concatenate([p[:, b, None, :] + np.einsum("nij,kj->nki", R[:, b], points)
                                   for b, points in enumerate(local) if len(points)], axis=1)
        np.testing.assert_array_equal(samples(R, p), expected)
        for keep in ([0], [1, 2], [3]):
            np.testing.assert_array_equal(samples(R, p, keep), expected[:, np.isin(groups, keep)])
