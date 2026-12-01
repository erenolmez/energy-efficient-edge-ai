"""Complementarity of the eight HPC classifiers against ResNet101 (offline, from saved per-model predictions).

For each model m: images where m is right and ResNet101 wrong ("wins"), and the reverse ("losses"). Whether wins
cluster by true class, by ResNet101 confidence, or by agreement between models; and the oracle ceilings at image,
class and batch level. Accuracy counts only (no AUROC/Brier). Descriptive: nothing here fits a routing policy.
"""
from __future__ import annotations

import numpy as np

from hpc.a40_serving import make_stream

NAMES = ["resnet18", "resnet34", "resnet50", "resnet101", "mobilenetv3_small", "mobilenetv3_large",
         "efficientnet_b0", "shufflenetv2_x1_0"]
SHORT = ["R18", "R34", "R50", "R101", "MNv3-S", "MNv3-L", "EffB0", "Shuf"]
REF = 3
BATCHES = (1, 8, 16, 32, 64, 128)


def batch_oracle(correct, b, rng, draws=20):
    """Mean over random request streams of max_m (correct images of m in the request) / b."""
    n = correct.shape[1]
    vals = []
    for _ in range(1 if b == 1 else draws):
        bt = make_stream(n, b, rng)[0]
        cb = correct[:, bt].sum(2)                     # m x nb
        vals.append(cb.max(0).mean() / b)
    return 100 * float(np.mean(vals))


def class_table_best(correct, labels, mask):
    """Per true class: the model with the most correct images among `mask` (ties -> ResNet101, then cheaper index)."""
    acc = np.zeros((100, correct.shape[0]))
    for c in range(100):
        sel = mask & (labels == c)
        acc[c] = correct[:, sel].mean(1) if sel.any() else 0
    best = np.empty(100, int)
    for c in range(100):
        top = np.flatnonzero(acc[c] >= acc[c].max() - 1e-12)
        best[c] = REF if REF in top else top[0]
    return best, acc


def analyse(preds, confs, labels, rng_seed=0, fit_mask=None, eval_mask=None, perms=500):
    """preds, confs: 8 x n. fit_mask: images whose per-class table defines the out-of-sample class oracle
    (None -> in-sample only). eval_mask: images analysed."""
    n = labels.shape[0]
    ev = np.ones(n, bool) if eval_mask is None else eval_mask
    correct_all = preds == labels[None]
    C = correct_all[:, ev]
    P, K, L = preds[:, ev], confs[:, ev], labels[ev]
    cr = C[REF]
    rng = np.random.default_rng(rng_seed)
    out = dict(images=int(ev.sum()), accuracy={SHORT[j]: 100 * float(C[j].mean()) for j in range(8)})
    out["oracle_image_all8"] = 100 * float(C.any(0).mean())
    out["oracle_image_pair_with_r101"] = {SHORT[j]: 100 * float((C[j] | cr).mean()) for j in range(8) if j != REF}
    out["oracle_image_without"] = {SHORT[j]: 100 * float(np.delete(C, j, 0).any(0).mean()) for j in range(8)}
    # class oracles
    best_in, acc_in = class_table_best(C, L, np.ones(len(L), bool))
    out["oracle_class_in_sample"] = 100 * float(C[best_in[L], np.arange(len(L))].mean())
    out["oracle_class_in_sample_models"] = {SHORT[j]: int((best_in == j).sum()) for j in range(8)}
    if fit_mask is not None:
        best_fit, _ = class_table_best(correct_all, labels, fit_mask)
        out["class_table_true_class_out_of_sample"] = 100 * float(C[best_fit[L], np.arange(len(L))].mean())
        out["class_table_true_class_out_of_sample_models"] = {SHORT[j]: int((best_fit == j).sum()) for j in range(8)}
    # batch oracles (one model per request; the model chosen with hindsight)
    out["oracle_batch"] = {str(b): batch_oracle(C, b, np.random.default_rng([rng_seed, b])) for b in BATCHES}
    # pairwise wins/losses and clustering
    wrong_ref = ~cr
    qs = np.quantile(K[REF], [0.2, 0.4, 0.6, 0.8])
    qbin = np.digitize(K[REF], qs)                       # 0 = least confident fifth of ResNet101's answers
    agree = (P[[j for j in range(8) if j != REF]] == P[REF][None]).sum(0)   # other models sharing ResNet101's answer
    out["per_model"] = {}
    for j in range(8):
        if j == REF:
            continue
        win, loss = C[j] & ~cr, ~C[j] & cr
        wins_c = np.bincount(L[win], minlength=100)
        loss_c = np.bincount(L[loss], minlength=100)
        top10 = np.sort(wins_c)[::-1][:10].sum() / max(win.sum(), 1)
        # null: the same number of wins spread at random over ResNet101's mistakes
        widx = np.flatnonzero(wrong_ref)
        null = []
        for _ in range(perms):
            pick = rng.choice(widx, int(win.sum()), replace=False)
            null.append(np.sort(np.bincount(L[pick], minlength=100))[::-1][:10].sum() / max(win.sum(), 1))
        net_c = wins_c - loss_c
        d = dict(wins=int(win.sum()), losses=int(loss.sum()), net=int(win.sum() - loss.sum()),
                 wins_pct_of_images=100 * float(win.mean()),
                 classes_with_net_gain=int((net_c > 0).sum()), net_gain_in_those_classes=int(net_c[net_c > 0].sum()),
                 wins_top10_class_share=100 * float(top10), wins_top10_null_mean=100 * float(np.mean(null)),
                 wins_top10_null_p95=100 * float(np.percentile(null, 95)),
                 by_r101_conf_quintile=[dict(quintile=q + 1, r101_wrong=int((wrong_ref & (qbin == q)).sum()),
                                             wins=int((win & (qbin == q)).sum()), losses=int((loss & (qbin == q)).sum()))
                                        for q in range(5)],
                 by_agreement=[dict(others_agree_with_r101=k, images=int((agree == k).sum()),
                                    wins=int((win & (agree == k)).sum()), losses=int((loss & (agree == k)).sum()))
                               for k in range(8)])
        out["per_model"][SHORT[j]] = d
    out["by_agreement_all"] = [dict(others_agree_with_r101=k, images=int((agree == k).sum()),
                                    r101_acc=100 * float(cr[agree == k].mean()) if (agree == k).any() else None,
                                    any_model_right_pct=100 * float(C[:, agree == k].any(0).mean()) if (agree == k).any() else None)
                               for k in range(8)]
    out["by_r101_conf_quintile_all"] = [dict(quintile=q + 1, r101_acc=100 * float(cr[qbin == q].mean()),
                                             any_other_right_when_r101_wrong=int((wrong_ref & (qbin == q) &
                                                                                   np.delete(C, REF, 0).any(0)).sum()),
                                             r101_wrong=int((wrong_ref & (qbin == q)).sum()))
                                        for q in range(5)]
    return out


def class_stability(preds, labels, mask_a, mask_b):
    """Per class and model: (acc_m - acc_R101) on split a vs split b. Pearson r, and for the classes where m beats
    ResNet101 on a, the net gain on b (accuracy pp on those classes' images)."""
    C = preds == labels[None]
    res = {}
    for j in range(8):
        if j == REF:
            continue
        da, db, nb_c = np.zeros(100), np.zeros(100), np.zeros(100)
        for c in range(100):
            sa, sb = mask_a & (labels == c), mask_b & (labels == c)
            da[c] = (C[j, sa].astype(float) - C[REF, sa]).mean()
            db[c] = (C[j, sb].astype(float) - C[REF, sb]).mean()
            nb_c[c] = sb.sum()
        pos = da > 0
        res[SHORT[j]] = dict(pearson_r=float(np.corrcoef(da, db)[0, 1]), classes_better_on_a=int(pos.sum()),
                             mean_gain_on_a_pp=100 * float(np.average(da[pos], weights=nb_c[pos])) if pos.any() else None,
                             mean_gain_on_b_pp=100 * float(np.average(db[pos], weights=nb_c[pos])) if pos.any() else None,
                             still_better_on_b=int((pos & (db > 0)).sum()))
    return res


def markdown(res, title):
    L = [f"## {title}", "", f"Images: {res['images']}. Accuracy: " +
         ", ".join(f"{k} {v:.2f}%" for k, v in res["accuracy"].items()), "",
         f"Oracle ceilings (accuracy): image-level any of 8 = {res['oracle_image_all8']:.2f}%; class-level (best model per "
         f"true class, in-sample) = {res['oracle_class_in_sample']:.2f}%"
         + (f"; best-per-true-class table fitted on development, applied here = "
            f"{res['class_table_true_class_out_of_sample']:.2f}%" if "class_table_true_class_out_of_sample" in res else "")
         + "; ResNet101 alone = " + f"{res['accuracy']['R101']:.2f}%.", "",
         "Batch-level oracle (one model per request, chosen with hindsight): " +
         ", ".join(f"B{b} {v:.2f}%" for b, v in res["oracle_batch"].items()), "",
         "| model | wins (m right, R101 wrong) | losses | net | R101 or m right | classes with net gain | "
         "wins in top-10 classes (null mean / p95) |", "|---|---|---|---|---|---|---|"]
    for k, d in res["per_model"].items():
        L.append(f"| {k} | {d['wins']} ({d['wins_pct_of_images']:.2f}%) | {d['losses']} | {d['net']:+d} | "
                 f"{res['oracle_image_pair_with_r101'][k]:.2f}% | {d['classes_with_net_gain']} (+{d['net_gain_in_those_classes']}) | "
                 f"{d['wins_top10_class_share']:.1f}% ({d['wins_top10_null_mean']:.1f}% / {d['wins_top10_null_p95']:.1f}%) |")
    L += ["", "Wins by ResNet101 confidence quintile (Q1 = least confident fifth): wins / losses", "",
          "| model | " + " | ".join(f"Q{q}" for q in range(1, 6)) + " |", "|---|" + "---|" * 5]
    for k, d in res["per_model"].items():
        L.append(f"| {k} | " + " | ".join(f"{r['wins']} / {r['losses']}" for r in d["by_r101_conf_quintile"]) + " |")
    L.append("| R101 accuracy | " + " | ".join(f"{r['r101_acc']:.1f}%" for r in res["by_r101_conf_quintile_all"]) + " |")
    L += ["", "Wins by agreement (how many of the other 7 models give ResNet101's answer): wins / losses", "",
          "| model | " + " | ".join(str(k) for k in range(8)) + " |", "|---|" + "---|" * 8]
    for k, d in res["per_model"].items():
        L.append(f"| {k} | " + " | ".join(f"{r['wins']} / {r['losses']}" for r in d["by_agreement"]) + " |")
    L.append("| images | " + " | ".join(str(r["images"]) for r in res["by_agreement_all"]) + " |")
    L.append("| R101 accuracy | " + " | ".join("-" if r["r101_acc"] is None else f"{r['r101_acc']:.1f}%"
                                               for r in res["by_agreement_all"]) + " |")
    L.append("| any model right | " + " | ".join("-" if r["any_model_right_pct"] is None else f"{r['any_model_right_pct']:.1f}%"
                                                  for r in res["by_agreement_all"]) + " |")
    return "\n".join(L)


def stability_markdown(st, title):
    L = [f"## {title}", "", "Per class: (model accuracy - ResNet101 accuracy). r = correlation of that per-class "
         "difference between the two splits; 'classes better on A' are the classes where the model beats ResNet101 on A, "
         "and the gain columns are the image-weighted accuracy gain on those classes on A and on B.", "",
         "| model | r | classes better on A | gain on A | gain on B | still better on B |", "|---|---|---|---|---|---|"]
    for k, d in st.items():
        ga = "-" if d["mean_gain_on_a_pp"] is None else f"{d['mean_gain_on_a_pp']:+.1f} pp"
        gb = "-" if d["mean_gain_on_b_pp"] is None else f"{d['mean_gain_on_b_pp']:+.1f} pp"
        L.append(f"| {k} | {d['pearson_r']:+.2f} | {d['classes_better_on_a']} | {ga} | {gb} | {d['still_better_on_b']} |")
    return "\n".join(L)
