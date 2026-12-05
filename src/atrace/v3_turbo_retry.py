"""Memoize identical controller and IK queries across TRACE's immediately paired retry."""
from copy import deepcopy

import numpy as np


def _coordinates(*values):
    # Shape and all float64 bits matter, including orientation and nullspace reference.
    parts = []
    for value in values:
        if value is None:
            parts.append(None)
        else:
            array = np.asarray(value, dtype=np.float64)
            parts.append((array.shape, array.tobytes()))
    return tuple(parts)


class RetryCache:
    def __init__(self):
        self.pair = None
        self.following_straight = False
        self.hits = {}

    def callbacks(self, req, snapshot, finger, arm, ik):
        self.hits = {"arm": 0, "ik": 0}
        previous = self.pair
        pairing = self.following_straight
        self.pair = None
        self.following_straight = False
        state = (float(finger), req.holding, _coordinates(req.start_q, req.start_R, req.start_p))
        if req.mode == "straight":
            saved_arm, saved_ik = {}, {}
            req._turbo_dense_failures = {}
            self.pair = (snapshot, state, saved_arm, saved_ik, req._turbo_dense_failures)
            def record(fn, store):
                def query(*args):
                    result = fn(*args)
                    if len(store) < 48:
                        store[_coordinates(*args)] = deepcopy(result)
                    return result
                return query
            return record(arm, saved_arm), record(ik, saved_ik)
        if not pairing or previous is None or snapshot is not previous[0] or state != previous[1]:
            return arm, ik
        req._turbo_dense_failures = previous[4]
        def reuse(fn, store, kind):
            def query(*args):
                key = _coordinates(*args)
                if key in store:
                    self.hits[kind] += 1
                    return deepcopy(store[key])
                return fn(*args)
            return query
        return reuse(arm, previous[2], "arm"), reuse(ik, previous[3], "ik")


def setup_retry_cache(tm):
    tm.retry_cache = RetryCache()
