"""Protocol boundaries for measured cohorts and the published offline estimate."""
import csv
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/v3_p22_gpu_libero10_full_20261206T153211Z"


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    return runpy.run_path(str(ROOT / "scripts/p22_eval/schedule.py"))


def test_single_episode_rejects_legacy_monitor(scheduler, monkeypatch):
    old = SimpleNamespace(SceneCollisionMonitor=lambda env, force_threshold_n=1.: None,
                          METRIC_VERSION="scene-contact-v3")
    monkeypatch.setitem(sys.modules, "libero10_collision", SimpleNamespace(collision=old))
    with pytest.raises(RuntimeError, match="Update Libero10-Collision"):
        scheduler["benchmark_protocol"]()


def test_batch_requires_matching_measurements(scheduler):
    verify = scheduler["validate_protocol"]
    meta = dict(benchmark_commit="test-commit", monitor_sha256="test-hash", metric_version="scene-contact-v3")
    protocol = dict(force_threshold_n=1., fixture_impact_threshold_n=15., min_physics_substeps=5)
    cohort = dict(meta, protocol=protocol)
    measured = dict(meta, **protocol, score_basis="measured")
    verify(cohort, cohort.copy(), measured)
    for change in (dict(benchmark_commit="other"), dict(monitor_sha256="other"),
                   dict(score_basis="offline_estimate"), dict(min_physics_substeps=1),
                   dict(fixture_impact_threshold_n=1.)):
        with pytest.raises(ValueError, match="measured results"):
            verify(cohort, cohort.copy(), {**measured, **change})


def test_published_estimate():
    result = json.loads((RUN / "results.json").read_text())
    with (RUN / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({(r["task"], r["episode"]) for r in rows}) == 100
    assert {r["score_basis"] for r in rows} == {result["score_basis"]} == {"offline_estimate"}
    assert {r["benchmark_commit"] for r in rows} == {result["benchmark_commit"]}
    for row in rows:
        assert (row["success_wo_collision"] == "True") == (
            row["raw_goal_success"] == row["scene_collision_free"] == "True")
    for task, metrics in [(None, result["suite"]), *result["per_task"].items()]:
        group = [r for r in rows if task is None or r["task"] == task]
        hits = [r for r in group if r["success_wo_collision"] == "True"]
        assert len(hits) == metrics["success_wo_collision_count"]
        assert len(hits) / len(group) == metrics["success_wo_collision_rate"]
        for key in ("model_queries", "execution_time_s"):
            assert metrics[key]["mean"] == pytest.approx(sum(float(r[key]) for r in hits) / len(hits))
