"""Recompute every table of the report from the data in ./data (CPU only, NumPy only, < 1 minute).

    python reproduce_report.py            # print the tables and write numbers.json

Numbers marked [pairs] are recomputed here from the score of every failure-success pair, including the 95 % intervals
(2,000 resamples of whole initial scenes within each task, seed 20261118). Numbers marked [table] need the rollouts or
the released checkpoints to recompute; they are read from the result tables of the full pipeline.

A pair score is 1 if the failed run got the higher risk, 0.5 for a tie and 0 otherwise. AUROC = mean pair score x 100.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
N_TASKS, SCENES_PER_TASK, N_BOOT, SEED = 10, 50, 2000, 20261118
N_SCENES = N_TASKS * SCENES_PER_TASK
OUT = {}


def read(name):
    p = DATA / name
    fh = gzip.open(p, "rt", encoding="utf-8", newline="") if p.suffix == ".gz" else open(p, encoding="utf-8", newline="")
    with fh:
        return list(csv.DictReader(fh))


def pick(rows, **key):
    got = [r for r in rows if all(r[k] == v for k, v in key.items())]
    assert len(got) == 1, (key, len(got))
    return got[0]


def bootstrap_weights():
    """How often each scene is drawn in each resample; scenes are resampled within their task."""
    rng = np.random.default_rng(SEED)
    w = np.zeros((N_BOOT, N_SCENES))
    for t in range(N_TASKS):
        w[:, t * SCENES_PER_TASK:(t + 1) * SCENES_PER_TASK] = rng.multinomial(
            SCENES_PER_TASK, np.full(SCENES_PER_TASK, 1 / SCENES_PER_TASK), size=N_BOOT)
    return w


W = bootstrap_weights()


def auroc(values, scene, mask=None):
    """(point estimate, bootstrap distribution) of the mean pair score."""
    if mask is not None:
        values, scene = values[mask], scene[mask]
    n = np.bincount(scene, minlength=N_SCENES).astype(float)
    s = np.bincount(scene, weights=values, minlength=N_SCENES)
    return values.mean(), (W @ s) / (W @ n)


def minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def show(key, est, scale=100, signed=False, kind="pairs"):
    if len(est) == 2:
        v, lo, hi = est[0], *np.percentile(est[1], [2.5, 97.5])
    else:
        v, lo, hi = est
    v, lo, hi = (scale * float(x) for x in (v, lo, hi))
    OUT[key] = [v, lo, hi]
    f = "+.1f" if signed else ".1f"
    print(f"  {key:<58} {v:{f}} [{lo:{f}}, {hi:{f}}]   [{kind}]")


def value(key, v, fmt=".1f"):
    OUT[key] = float(v)
    print(f"  {key:<58} {float(v):{fmt}}   [table]")


def table(key, row, cols, scale=100, signed=False):
    show(key, tuple(float(row[c]) for c in cols), scale, signed, "table")


def rq1():
    print("\nRQ1  task difficulty (released data)")
    rows, boot = read("rq1_seen_settings.csv"), read("rq1_bootstrap.csv")
    for b in ("pi0_libero", "openvla_libero", "groot_robocasa", "pi05_robocasa", "pi05_robocasa_multistage"):
        act, look = pick(rows, benchmark=b, detector="full"), pick(rows, benchmark=b, detector="task_prior")
        value(f"{b}: cross-task share of pairs (%)", 100 * (1 - float(act["n_within_pairs"]) / float(act["n_pairs"])), ".0f")
        value(f"{b}: ActProbe", 100 * float(act["mean"]))
        value(f"{b}: lookup table", 100 * float(look["mean"]))
        d = pick(boot, benchmark=b, protocol="seen", metric="PAPER", seedset="ens", kind="diff", detector="full - task_prior")
        table(f"{b}: ActProbe - lookup", d, ("point", "ep_lo", "ep_hi"), signed=True)
    nine = [r for r in read("rq1_nine_cells.csv") if r["group"].startswith("nine (original") and r["window"] == "cohort"]
    value("nine settings, pooled: ActProbe - STAC-Single", pick(nine, metric="PAPER")["diff_ens"], "+.1f")
    value("nine settings, same task: ActProbe - STAC-Single", pick(nine, metric="RUN")["diff_ens"], "+.2f")
    safe = read("rq1_safe_main_table.csv")
    for i, name in (("S-SEEN-POOL-MEAN", "seen, pooled"), ("S-SEEN-SAME-MEAN", "seen, same task"),
                    ("S-UNS-POOL-MEAN", "unseen, pooled"), ("S-UNS-SAME-MEAN", "unseen, same task")):
        table(f"SAFE data, {name}: SAFE-LSTM - STAC-Single", pick(safe, id=i), ("value", "lo95", "hi95"), signed=True)


def rq2(det):
    print("\nRQ2  initial scene (SmolVLA, LIBERO-10)")
    rows = read("rq2_scene_decomposition.csv")
    for d, name in (("stac_single", "STAC-Single"), ("full", "ActProbe"), ("safe_lstm", "SAFE-LSTM")):
        for cut, when in (("13", "Early"), ("25", "Mid")):
            for c, what in (("a", "same task"), ("c", "different scenes"), ("b", "same scene"), ("b-c", "same - different")):
                table(f"{name}, {when}, {what}", pick(rows, detector=d, cut_calls=cut, contrast=c),
                      ("auroc", "init_lo", "init_hi"), scale=1, signed=c == "b-c")
    for c, when in (("13", "Early"), ("25", "Mid")):
        v, scene = det[c]["STAC"], det[c]["scene"]
        show(f"STAC-Single, {when}, same scene (recomputed)", auroc(v, scene))
    seen = set()
    for r in read("rq2_time_curve.csv"):
        if r["fail_type"] == "ALL" and r["detector"] == "stac_single" and r["pairs"] == "E" and r["cut_steps"] in "50 80 130 180 250".split() and r["cut_steps"] not in seen:
            seen.add(r["cut_steps"])
            table(f"STAC-Single, same scene, step {r['cut_steps']}, {r['n_pairs']} pairs", r, ("share", "init_lo", "init_hi"))
    for r in read("rq2_scene_history.csv"):
        if r["score"] in ("E_m1", "E_m4"):
            table(f"outcome of {r['m']} other run(s) of the scene", r, ("auroc", "init_lo", "init_hi"))
    flips, rate = read("rq2_perturb_flips.csv"), read("rq2_perturb_failure_rate.csv")
    r = pick(flips, level_um="100")
    value("same state, new noise seed: outcome changed (%)", 100 * float(r["fresh_noise_level0_vs_s2_5"]))
    for um in ("0", "100", "1000", "3000", "10000"):
        r = pick(rate, level_um=um)
        value(f"objects moved {int(um) / 1000:g} mm: failure rate (%)", 100 * float(r["fail"]))
        if um != "0":
            table(f"objects moved {int(um) / 1000:g} mm: change of failure rate", r,
                  ("fail_minus_level0", "fail_minus_level0_init_lo", "fail_minus_level0_init_hi"), signed=True)
            table(f"objects moved {int(um) / 1000:g} mm: outcome changed (%)", pick(flips, level_um=um),
                  ("dis_vs_level0", "dis_vs_level0_init_lo", "dis_vs_level0_init_hi"))


def rq3(det):
    print("\nRQ3  motion-matched pairs (same scene)")
    names = {"STAC": "STAC-Single", "ACTPROBE": "ActProbe", "SAFE": "SAFE-LSTM", "MOTION": "rule: total path",
             "MOTIONL5": "rule: recent motion"}
    for c, when in (("25", "Mid"), ("13", "Early")):
        x = det[c]
        print(f"  -- {when}: {len(x['scene'])} pairs, different path {x['FAR'].sum()}, similar path {x['NEAR'].sum()}, "
              f"similar path and recent motion {(x['NEAR'] & x['NEARL5']).sum()}")
        est = {}
        for d, name in names.items():
            a = est[d, "all"] = auroc(x[d], x["scene"])
            f = auroc(x[d], x["scene"], x["FAR"])
            n = est[d, "near"] = auroc(x[d], x["scene"], x["NEAR"])
            show(f"{name}, {when}, all pairs", a)
            show(f"{name}, {when}, different path", f)
            show(f"{name}, {when}, similar path", n)
            show(f"{name}, {when}, lost above chance (%)", tuple(1 - (n[i] - .5) / (a[i] - .5) for i in (0, 1)))
        for k in ("all", "near"):
            show(f"recent motion - ActProbe, {when}, {k} pairs", minus(est["MOTIONL5", k], est["ACTPROBE", k]), signed=True)
        show(f"ActProbe, {when}, similar path and recent motion", auroc(x["ACTPROBE"], x["scene"], x["NEAR"] & x["NEARL5"]))


def combined():
    print("\nRQ1-RQ3 combined  advantage over chance at Mid: same-task pairs -> same-scene pairs with similar motion")
    for d in ("STAC-Single", "ActProbe", "SAFE-LSTM"):
        first, last = OUT[f"{d}, Mid, same task"][0], OUT[f"{d}, Mid, similar path"][0]
        key = f"{d}, Mid, lost from same task to similar path (%)"
        OUT[key] = 100 * (first - last) / (first - 50)
        print(f"  {key:<58} {OUT[key]:.1f}   [{first:.1f} -> {last:.1f}]")


def rq4(det):
    print("\nRQ4  vision beyond action and proprioception (same scene)")
    for c, when in (("13", "Early"), ("25", "Mid")):
        x = det[c]
        e = {m: auroc(x[m], x["scene"]) for m in ("M4", "M6", "M7")}
        for m in e:
            show(f"{m}, {when}", e[m])
        for a, b in (("M7", "M4"), ("M6", "M4"), ("M7", "M6")):
            show(f"{a} - {b}, {when}", minus(e[a], e[b]), signed=True)
    seven = read("rq4_seven_inputs.csv")
    for c, when in (("13", "Early"), ("25", "Mid")):
        for m in range(1, 8):
            table(f"M{m}, {when} (LSTM)", pick(seven, pairing="within-scene", cutoff=c, probe="lstm", quantity=f"AUROC(M{m})"),
                  ("point", "init_lo", "init_hi"))
    for m in (3, 4, 7):
        table(f"M{m}, Mid (logistic regression)", pick(seven, pairing="within-scene", cutoff="25", probe="lr", quantity=f"AUROC(M{m})"),
              ("point", "init_lo", "init_hi"))
    for c, when in (("13", "Early"), ("25", "Mid")):
        table(f"M7 - M4, {when} (logistic regression)", pick(read("rq4_paired_contrasts.csv"), pairing="within-scene", cutoff=c,
              probe="lr", quantity="M7 - M4"), ("point", "init_lo", "init_hi"), signed=True)
        table(f"frame swap in M7, {when}: swapped - original", pick(read("rq4_swap.csv"), c=c), ("delta_point", "delta_init_lo",
              "delta_init_hi"), signed=True)
    table("object lifted, from images", [r for r in read("rq4_lift_probe.csv") if r["row"] == "image" and "(task, call)" in r["kind"]][0],
          ("auroc", "lo95", "hi95"))
    table("object lifted, from proprioception, task and time", [r for r in read("rq4_lift_probe.csv") if r["row"] == "proprio_tc_hgb"
          and "(task, call) strata" in r["kind"]][0], ("auroc", "lo95", "hi95"))
    table("object lifted, images added to proprioception", pick(read("rq4_lift_differences.csv"),
          row="proprio_tc_img_hgb|strat - proprio_tc_hgb|strat"), ("auroc", "lo95", "hi95"), signed=True)

    def by_pair(name):
        rows = read(name)
        return rows, np.array([int(r["scene"]) for r in rows])

    rows, scene = by_pair("pairs_gated_fusion.csv.gz")
    for lab in ("true", "perm"):
        e = {g: auroc(np.mean([[float(r[f"{lab}.{g}.s{s}"]) for r in rows] for s in range(3)], axis=0), scene)
             for g in ("GF4", "GF6", "GF7")}
        for g in e:
            show(f"{g} ({lab} labels)", e[g])
        for a, b in (("GF7", "GF4"), ("GF7", "GF6"), ("GF6", "GF4")):
            show(f"{a} - {b} ({lab} labels)", minus(e[a], e[b]), signed=True)
    rows, scene = by_pair("pairs_training_diagnostics.csv.gz")
    g = {k: auroc(np.array([float(r["true-" + k]) for r in rows]), scene) for k in
         [f"{m}-p{p}-{u}-A100" for m in ("GF4", "GF7") for p, u in (("025", "u1"), ("050", "u1"), ("075", "u1"), ("100", "u0"))]
         + ["GF4-p100-u0-A10", "GF7-p100-u0-A10"]}
    delta = {}
    for p, u in (("025", "u1"), ("050", "u1"), ("075", "u1"), ("100", "u0")):
        for m in ("GF4", "GF7"):
            show(f"{m}, {int(p)} % of training scenes", g[f"{m}-p{p}-{u}-A100"])
        delta[p] = minus(g[f"GF7-p{p}-{u}-A100"], g[f"GF4-p{p}-{u}-A100"])
        show(f"GF7 - GF4, {int(p)} % of training scenes", delta[p], signed=True)
    d10 = minus(g["GF7-p100-u0-A10"], g["GF4-p100-u0-A10"])
    show("change of GF7 - GF4, early stopping -> 100 epochs", minus(delta["100"], d10), signed=True)
    show("change of GF7 - GF4, 25 % -> 100 % of training scenes", minus(delta["100"], delta["025"]), signed=True)
    for m in ("GF4", "GF7"):
        show(f"{m}: gain from 25 % -> 100 % of training scenes", minus(g[f"{m}-p100-u0-A100"], g[f"{m}-p025-u1-A100"]), signed=True)
    rows, scene = by_pair("pairs_reap.csv.gz")
    e = {m: auroc(np.mean([[float(r[f"{m}.s{s}"]) for r in rows] for s in range(3)], axis=0), scene) for m in ("ReAP", "M4", "M7")}
    show("ReAP (adapted), Mid", e["ReAP"])
    for m in ("M4", "M7"):
        show(f"ReAP - {m}, Mid", minus(e["ReAP"], e[m]), signed=True)
    for r in read("rq4_pi05_levels.csv"):
        if r["probe"] == "lstm" and r["cutoff_role"] == "aligned" and r["group"] in ("M4", "M7"):
            table(f"pi0.5, step {r['env_steps']}, {r['group']}, {r['n_pairs']} pairs", r, ("point", "init_lo", "init_hi"))
    for r in read("rq4_pi05_contrasts.csv"):
        if r["probe"] == "lstm" and r["cutoff_role"] == "aligned" and r["contrast"] == "M7 - M4":
            table(f"pi0.5, step {r['env_steps']}, M7 - M4", r, ("point", "init_lo", "init_hi"), signed=True)


def load_detectors():
    rows, out = read("pairs_detectors_motion.csv.gz"), {}
    for c in ("13", "25"):
        r = [x for x in rows if x["c"] == c]
        d = {k: np.array([float(x["v_" + k]) for x in r]) for k in ("STAC", "ACTPROBE", "SAFE", "M4", "M6", "M7", "MOTION", "MOTIONL5")}
        d.update({k: np.array([x["in_" + k] == "1" for x in r]) for k in ("NEAR", "FAR", "NEARL5")})
        d["scene"] = np.array([int(x["scene"]) for x in r])
        out[c] = d
    return out


if __name__ == "__main__":
    detectors = load_detectors()
    rq1()
    rq2(detectors)
    rq3(detectors)
    combined()
    rq4(detectors)
    (HERE / "numbers.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
    print(f"\n{len(OUT)} values written to numbers.json")
