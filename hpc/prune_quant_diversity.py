"""Do pruned and INT8 variants of the 128px bank add error diversity over ResNet101 (unpruned FP32)?

Input: bankq_dev.npz (and optionally bankq_test.npz) from hpc/quantize_imagenet128.py. Numpy only.
Usage:  python hpc/prune_quant_diversity.py QUANT_DIR OUT_DIR

Evaluation slices of the dev file:
  router_train 3k  and  router_calibration 2k: never used to train or select any classifier (main numbers)
  classifier_validation 5k: used to pick every checkpoint (unpruned and pruned), so it is optimistic
The class-lookup ceiling picks one model per class on router_train 3k and scores it on router_calibration 2k.
Test (role 2) is only reported if bankq_test.npz exists; it is a follow-up on an already-seen test set.
"""
import json
import sys
from pathlib import Path

import numpy as np

REF = "resnet101__p0__fp32"
SHORT = {"resnet18": "R18", "resnet34": "R34", "resnet50": "R50", "resnet101": "R101", "mobilenetv3_small": "MNS",
         "mobilenetv3_large": "MNL", "efficientnet_b0": "EB0", "shufflenetv2_x1_0": "SH"}


def short(name):
    arch, level, prec = name.split("__")
    return f"{SHORT[arch]} {level}{'' if prec == 'fp32' else ' int8'}"


def jaccard(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def metrics(C, pred, y, names, ref, base8):
    """Per-model statistics against the reference model on one evaluation slice."""
    rows = []
    all8_wrong = ~C[base8].any(0)
    cls_ref = np.array([C[ref][y == k].mean() for k in range(100)])
    E = ~C
    for i, n in enumerate(names):
        win = int((C[i] & ~C[ref]).sum()); loss = int((~C[i] & C[ref]).sum())
        p, q = E[i].mean(), E[ref].mean()
        indep = p * q / (p + q - p * q) if p + q > 0 else 1.0
        cls = np.array([C[i][y == k].mean() for k in range(100)])
        rows.append(dict(model=n, acc=100 * C[i].mean(), wins=win, losses=loss,
                         z=(win - loss) / np.sqrt(win + loss) if win + loss else 0.0,
                         oracle_with_ref=100 * (C[i] | C[ref]).mean(),
                         right_where_all8_wrong=int((C[i] & all8_wrong).sum()),
                         err_jaccard=jaccard(E[i], E[ref]), jaccard_x_chance=jaccard(E[i], E[ref]) / indep,
                         disagree=100 * (pred[i] != pred[ref]).mean(),
                         class_r=float(np.corrcoef(cls, cls_ref)[0, 1]) if i != ref else 1.0))
    return rows


def own_base(names):
    """Index of each variant's own unpruned FP32 model."""
    return {i: names.index(f"{n.split('__')[0]}__p0__fp32") for i, n in enumerate(names)}


def main():
    qdir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dev = np.load(qdir / "bankq_dev.npz")
    names = [str(n) for n in dev["names"]]
    ref = names.index(REF)
    base8 = [i for i, n in enumerate(names) if n.endswith("__p0__fp32")]
    assert len(base8) == 8, base8
    split_role = {"router_train 3k": None, "router_calibration 2k": dev["role"] == 1,
                  "classifier_validation 5k (selection, optimistic)": None}
    role = dev["role"]
    n_val = 5000
    pos = np.arange(len(role))
    split_role["classifier_validation 5k (selection, optimistic)"] = (role == 0) & (pos < n_val)
    split_role["router_train 3k"] = (role == 0) & (pos >= n_val)
    slices = {k: (dev["logits"][:, m].argmax(2), dev["labels"][m]) for k, m in split_role.items()}
    if (qdir / "bankq_test.npz").is_file():
        test = np.load(qdir / "bankq_test.npz")
        assert [str(n) for n in test["names"]] == names
        slices["test 10k (follow-up, seen before)"] = (test["logits"].argmax(2), test["labels"])

    result, lines = dict(models=names, slices={}), []
    lines += ["# Pruned and INT8 variants of the 128px bank: diversity against ResNet101", "",
              "Reference: unpruned FP32 ResNet101 of the current bank. Wins = variant right where R101 is wrong; "
              "losses = the reverse; z = (wins - losses) / sqrt(wins + losses). 'all-8 wrong' counts images the "
              "variant gets right while all eight unpruned FP32 models are wrong. Error Jaccard 'x chance' > 1 means "
              "more shared errors than independent models of the same accuracy would have. class r = correlation of "
              "per-class accuracy with R101. 'own p0' = disagreement with the same architecture's unpruned FP32 model.", ""]
    for sname, (pred, y) in slices.items():
        C = pred == y[None]
        rows = metrics(C, pred, y, names, ref, base8)
        own = own_base(names)
        for i, r in enumerate(rows):
            r["disagree_own_p0"] = 100 * float((pred[i] != pred[own[i]]).mean())
        pools = {"8 unpruned FP32": base8,
                 "+ pruned FP32": [i for i, n in enumerate(names) if n.endswith("fp32")],
                 "+ unpruned INT8": base8 + [i for i, n in enumerate(names) if "__p0__int8" in n],
                 "all variants": list(range(len(names)))}
        oracle = {k: 100 * float(C[v].any(0).mean()) for k, v in pools.items()}
        result["slices"][sname] = dict(n=int(len(y)), rows=rows, any_model_oracle=oracle)
        lines += [f"## {sname} (n = {len(y)})", "",
                  "| model | acc | wins | losses | z | R101-or-model | all-8 wrong | err Jaccard | x chance | disagree % | own p0 disagree % | class r |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {short(r['model'])} | {r['acc']:.2f} | {r['wins']} | {r['losses']} | {r['z']:+.1f} | "
                         f"{r['oracle_with_ref']:.2f} | {r['right_where_all8_wrong']} | {r['err_jaccard']:.3f} | "
                         f"{r['jaccard_x_chance']:.2f} | {r['disagree']:.1f} | {r['disagree_own_p0']:.1f} | {r['class_r']:.3f} |")
        lines += ["", "Any-model oracle (a perfect per-image picker): " +
                  "; ".join(f"{k} {v:.2f}" for k, v in oracle.items()), ""]

    # Class-lookup ceiling: true class known, best model per class picked on router_train, scored on calibration.
    pick_pred, pick_y = slices["router_train 3k"]
    cal_pred, cal_y = slices["router_calibration 2k"]
    pickC, calC = pick_pred == pick_y[None], cal_pred == cal_y[None]
    look = {}
    for k, pool in pools_for(names, base8).items():
        choice = [pool[int(np.argmax([pickC[i][pick_y == c].mean() + (1e-9 if i == ref else 0) for i in pool]))]
                  for c in range(100)]
        acc = 100 * float(np.mean([calC[choice[c]][cal_y == c].mean() for c in range(100)]))
        look[k] = dict(acc=acc, models_used=sorted({short(names[i]) for i in choice}))
    result["class_lookup_ceiling_rt3k_to_cal2k"] = look
    lines += ["## Class-lookup ceiling (best model per class picked on router_train 3k, scored on calibration 2k)", "",
              "| pool | cal2k accuracy | models used |", "|---|---|---|"]
    lines += [f"| {k} | {v['acc']:.2f} | {', '.join(v['models_used'])} |" for k, v in look.items()]
    lines += ["", f"R101 alone on calibration 2k: {100 * calC[ref].mean():.2f}. Ties go to R101. "
              "Only 30 router_train images per class, so the per-class pick is noisy."]
    (out / "prune_quant_diversity.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "prune_quant_diversity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def pools_for(names, base8):
    return {"R101 only": [names.index(REF)],
            "8 unpruned FP32": base8,
            "8 unpruned + pruned FP32": [i for i, n in enumerate(names) if n.endswith("fp32")],
            "8 unpruned + INT8 of all": base8 + [i for i, n in enumerate(names) if n.endswith("int8")],
            "all variants": list(range(len(names)))}


if __name__ == "__main__":
    main()
