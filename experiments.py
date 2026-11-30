"""All experiments of the CONVOY study. Usage:
    python experiments.py [quick]
Results are written to <experiment>.json (one record per episode)."""
import json, os, sys, time
import numpy as np
from multiprocessing import Pool
from convoy_sim import Sim, Config
from convoy_conformal import GuardTable, ACIGuard, epsilon_per_score

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
OUT = "."
os.makedirs(OUT, exist_ok=True)

METHODS = {
    # name: (planner, priority, guard factory kwargs)
    "PIBT-G0":       ("pibt", "age", ("fixed", 0.0)),
    "PIBT-G1":       ("pibt", "age", ("fixed", 1.0)),
    "PIBT-G2":       ("pibt", "age", ("fixed", 2.0)),
    "PIBT-MargACI":  ("pibt", "age", ("aci", dict(bucketed=False))),
    "PIBT-StaticCP": ("pibt", "age", ("aci", dict(frozen_after=200))),
    "Resv-G1":       ("greedy", "hand", ("fixed", 1.0)),
    "Resv-LSACI":    ("greedy", "hand", ("aci", {})),
    "CONVOY":        ("pibt", "age", ("aci", {})),
    "CONVOY-central": ("pibt", "age", ("aci", dict(share="central"))),
    "CONVOY-local":  ("pibt", "age", ("aci", dict(share="none"))),
}


def make_guard(spec, extra=None):
    kind, arg = spec
    if kind == "fixed":
        return GuardTable(arg)
    kw = dict(arg); kw.update(extra or {})
    return ACIGuard(**kw)


def run_one(task):
    t0 = time.time()
    planner, priority, gspec = METHODS[task["method"]]
    cfg = Config(**task.get("cfg", {}))
    cfg.planner, cfg.priority = planner, priority
    guard = make_guard(gspec, task.get("guard", {}))
    sim = Sim(cfg, guard=guard, seed=task["seed"])
    m = sim.run(record=task.get("record", False))
    m.update(task)
    m["max_wait"] = float(sim.wait.max())
    m["gridlocked_end"] = int((sim.wait >= cfg.stuck_len).sum())
    m["wall_s"] = time.time() - t0
    m["calib_s"] = m["wall_s"] - m["plan_ms"] * cfg.T / 1000.0
    if task.get("record"):
        m["timeline"] = sim.timeline
        m["guard_trace"] = getattr(guard, "trace", [])
    return m


def cold_start(task):
    """Warm the guard on vendors V1-V4, then replace V4 by the unseen vendor V5."""
    planner, priority, gspec = METHODS[task["method"]]
    g = make_guard(gspec)
    cfgA = Config(N=task["N"], T=800, warmup=0)
    Sim(cfgA, guard=g, seed=task["seed"]).run()
    if hasattr(g, "reset_class"):
        g.reset_class(3)
    cfgB = Config(N=task["N"], T=task["TB"], warmup=0, vendor_ids=(0, 1, 2, 4))
    sim = Sim(cfgB, guard=g, seed=task["seed"] + 50)
    m = sim.run(record=True)
    ho = np.array(m["ho_by_pair"]); cf = np.array(m["conf_by_pair"])
    m["v5_conf_per_1k"] = 1000.0 * cf[:, 3].sum() / max(ho[:, 3].sum(), 1)
    m["timeline"] = sim.timeline
    m.update(task)
    return m


def run(name, tasks, fn=run_one):
    t0 = time.time()
    with Pool(2) as p:
        res = p.map(fn, tasks, chunksize=1)
    json.dump(res, open(f"{OUT}/{name}.json", "w"))
    print(f"{name}: {len(tasks)} episodes in {time.time() - t0:.0f}s", flush=True)
    return res


def seeds(n, base):
    return list(range(base, base + (max(2, n // 3) if QUICK else n)))


if __name__ == "__main__":
    only = sys.argv[2:] if len(sys.argv) > 2 else None
    exps = {}
    # E1 main comparison across fleet densities
    exps["main"] = [dict(method=m, seed=s, cfg=dict(N=N))
                    for N in (60, 90, 120, 150) for m in METHODS for s in seeds(10, 500)]
    # E2 ablation at N=120
    abl = [("CONVOY", {}, {}), ("PIBT-MargACI", {}, {}), ("PIBT-StaticCP", {}, {}),
           ("CONVOY-local", {}, {}), ("CONVOY-central", {}, {}), ("Resv-LSACI", {}, {}),
           ("CONVOY", dict(yield_humans=False), {"variant": "no-yield"})]
    exps["ablation"] = [dict(method=m, seed=s, cfg=dict(N=120, **c), **v)
                        for (m, c, v) in abl for s in seeds(10, 600)]
    # E3 sensitivity: alpha (frontier), fixed guard sweep, gamma, window
    sens = []
    for a in (0.005, 0.01, 0.02, 0.05, 0.1):
        for m in ("CONVOY", "PIBT-MargACI", "PIBT-StaticCP"):
            sens += [dict(method=m, seed=s, cfg=dict(N=120), guard=dict(alpha=a), alpha=a) for s in seeds(6, 700)]
    for gfix in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        sens += [dict(method="PIBT-G1", seed=s, cfg=dict(N=120), gfix=gfix) for s in seeds(6, 700)]
    for gam in (0.001, 0.002, 0.005, 0.01, 0.02):
        sens += [dict(method="CONVOY", seed=s, cfg=dict(N=120), guard=dict(gamma=gam), gamma=gam) for s in seeds(6, 700)]
    for w in (100, 200, 400, 800):
        sens += [dict(method="CONVOY", seed=s, cfg=dict(N=120), guard=dict(window=w), window=w) for s in seeds(6, 700)]
    exps["sensitivity"] = sens
    # E4 robustness: link severity, interference bursts, pedestrians, drift
    rob = []
    for sev in (0.5, 1.0, 2.0, 3.0):
        for m in ("CONVOY", "PIBT-G1", "PIBT-MargACI", "PIBT-StaticCP"):
            rob += [dict(method=m, seed=s, cfg=dict(N=120, severity=sev), severity=sev) for s in seeds(6, 800)]
    for br in (0.0, 1 / 1000, 1 / 500, 1 / 250):
        for m in ("CONVOY", "PIBT-G1", "PIBT-StaticCP"):
            rob += [dict(method=m, seed=s, cfg=dict(N=120, burst_rate=br), burst_rate=br) for s in seeds(6, 800)]
    for nh in (0, 8, 16, 24):
        for m in ("CONVOY", "PIBT-G1", "Resv-G1"):
            rob += [dict(method=m, seed=s, cfg=dict(N=120, n_humans=nh), n_humans=nh) for s in seeds(6, 800)]
    for m in ("CONVOY", "PIBT-G1", "PIBT-MargACI", "PIBT-StaticCP"):
        rob += [dict(method=m, seed=s, cfg=dict(N=120, severity_ramp=(0.5, 3.0)), drift="frequency") for s in seeds(8, 850)]
        rob += [dict(method=m, seed=s, cfg=dict(N=120, T=1200, lat_ramp=(1.0, 2.5), loc_ramp=(1.0, 2.0)), drift="conditional")
                for s in seeds(8, 850)]
    exps["robustness"] = rob
    # E5 generalization: unseen layout B
    exps["layoutB"] = [dict(method=m, seed=s, cfg=dict(N=N, layout="B"))
                       for N in (90, 150) for m in ("PIBT-G0", "PIBT-G1", "PIBT-MargACI", "PIBT-StaticCP", "Resv-G1", "CONVOY")
                       for s in seeds(8, 900)]
    # E11 stricter target for pedestrian-leaver streams (same seeds as the main comparison)
    exps["pedtarget"] = [dict(method="CONVOY", seed=s, cfg=dict(N=120), guard=dict(alpha_ped=ap), alpha_ped=ap)
                         for ap in (0.02, 0.005, 0.002) for s in seeds(10, 500)]
    # E9 privacy-utility of federated calibration sharing (sparse regime N=60)
    exps["privacy"] = [dict(method="CONVOY", seed=s, cfg=dict(N=60), guard=dict(sigma_dp=sg), sigma_dp=sg,
                            eps=float(epsilon_per_score(sg)))
                       for sg in (0.0, 0.5, 1.0, 2.0, 4.0) for s in seeds(8, 950)]
    # E8 time series under interference (record traces)
    exps["timeseries"] = [dict(method=m, seed=4242 + k, cfg=dict(N=120, T=1500, warmup=200, lat_ramp=(1.0, 2.5),
                                                              loc_ramp=(1.0, 2.0)), record=True)
                          for m in ("CONVOY", "PIBT-StaticCP", "PIBT-G1", "PIBT-MargACI") for k in range(4)]
    for name, tasks in exps.items():
        if only and name not in only:
            continue
        if name == "sensitivity":
            for t in tasks:
                if "gfix" in t:
                    METHODS[f"FIX-{t['gfix']}"] = ("pibt", "age", ("fixed", t["gfix"]))
                    t["method"] = f"FIX-{t['gfix']}"
        run(name, tasks)
    if not only or "coldstart" in only:
        cs = [dict(method=m, seed=s, N=120, TB=400) for m in ("CONVOY", "CONVOY-central", "CONVOY-local")
              for s in seeds(8, 1000)]
        run("coldstart", cs, cold_start)
