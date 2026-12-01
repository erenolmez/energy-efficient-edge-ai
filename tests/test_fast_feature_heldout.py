"""hpc/fast_feature_heldout.py: rule helpers, and the CPU dry run (lock built, test never opened)."""
import json

import numpy as np

from hpc import fast_feature_heldout as fh
from tests.test_feature_router_ablation import make_evidence
from tests.test_taylor_premodel import make_stage_a


def test_choose_matches_policy_rule():
    mp = np.array([[0.9, 0.85, 0.6], [0.9, 0.7, 0.6]])
    cost = np.array([10.0, 4.0, 1.0])
    assert fh.choose(mp, 0.0, cost, 0).tolist() == [0, 0]
    assert fh.choose(mp, 0.1, cost, 0).tolist() == [1, 0]   # 0.85-0.04 > 0.9-0.1
    assert fh.choose(mp, 1.0, cost, 0).tolist() == [2, 2]


def test_evaluate_lift_and_saving():
    correct = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], bool)   # model 1 right exactly where model 0 is wrong
    bt = np.array([[0, 1], [2, 3]])
    r = fh.evaluate(correct, bt, np.array([0, 1]), 0, cost=[2.0, 1.0])
    assert r["accuracy"] == 100 and r["ref_accuracy"] == 50 and r["random_accuracy"] == 50
    assert r["lift_pp"] == 50 and r["accounted_saving_pct"] == 25


def test_locked_cells_reads_policy():
    pol = {"locked": {f"{fh.ROUTER}|latency|64": dict(decision="route", lam=0.02, calibration_accuracy=84.1,
                                                      calibration_saving_pct=11.8)}}
    cells = fh.locked_cells(pol)
    assert cells[("latency", 64)]["decision"] == "route" and cells[("latency", 64)]["lam"] == 0.02
    assert cells[("energy", 8)]["decision"] == "fallback"


def test_dry_run_builds_lock_without_test(tmp_path, capsys):
    ev = make_evidence(tmp_path)
    sa = make_stage_a(tmp_path, ev)
    for name, batches in (("p", "shuffled"), ("pc", "class-coherent (4 classes per batch)")):
        locked = {f"{fh.ROUTER}|{o}|{b}": dict(decision="route", lam=0.02) for o in fh.OBJECTIVES for b in fh.BATCHES}
        (tmp_path / f"{name}.json").write_text(json.dumps(dict(
            meta=dict(roles=list(fh.POOL_ROLES), batches=batches), locked=locked)))
    np.savez(tmp_path / "s.npz", router_cost_batches=np.array(fh.BATCHES), router_latency_ms=np.ones(5),
             router_energy_mj=np.ones(5))
    out = tmp_path / "heldout"
    fh.main(["--base", str(tmp_path), "--evidence", str(ev), "--data", str(tmp_path / "cifar"), "--stage-a", str(sa),
             "--policy", str(tmp_path / "p.json"), "--policy-coherent", str(tmp_path / "pc.json"),
             "--scores", str(tmp_path / "s.npz"), "--output", str(out), "--device", "cpu", "--dry-run"])
    txt = capsys.readouterr().out
    assert "DRY RUN OK" in txt and not out.exists()
    assert "coherent4|energy|128" in txt
