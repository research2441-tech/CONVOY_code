"""Statistical summary used in the manuscript (writes summary.json)."""
import json, numpy as np, collections
from scipy.stats import wilcoxon

def load(n): return json.load(open(f"{n}.json"))

def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj

def rank_biserial(d):
    d = np.asarray(d); d = d[d != 0]
    if len(d) == 0: return 0.0
    from scipy.stats import rankdata
    r = rankdata(np.abs(d)); wp = r[d > 0].sum(); wn = r[d < 0].sum()
    return float((wp - wn) / (wp + wn))

def boot_ci(d, B=5000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d)
    m = rng.choice(d, (B, len(d)), replace=True).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def agg(xs, k):
    v = np.array([x[k] for x in xs], float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=len(v))

S = {}
main = load("main")
g = collections.defaultdict(list)
for x in main: g[(x["cfg"]["N"], x["method"])].append(x)
keys = ["throughput", "conf_per_1k", "conf_per_h", "miscoverage", "guard_mean", "stretch", "service_mean",
        "service_p95", "stuck", "gridlocked_end", "max_wait", "plan_ms", "calib_s", "wall_s", "handovers", "outage_frac"]
S["main"] = {f"{N}|{m}": {k: agg(v, k) for k in keys} for (N, m), v in g.items()}
tests = []
for N in (60, 90, 120, 150):
    conv = sorted(g[(N, "CONVOY")], key=lambda x: x["seed"])
    rows = []
    for m in ("PIBT-G1", "PIBT-G2", "PIBT-MargACI", "PIBT-StaticCP", "Resv-G1", "CONVOY-local"):
        base = sorted(g[(N, m)], key=lambda x: x["seed"])
        for metric in ("throughput", "conf_per_1k"):
            d = np.array([a[metric] - b[metric] for a, b in zip(conv, base)])
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            rows.append(dict(N=N, baseline=m, metric=metric, mean_diff=float(d.mean()),
                             rel=float(d.mean() / np.mean([b[metric] for b in base])),
                             ci=boot_ci(d), p=float(p), r=rank_biserial(d)))
    adj = holm([r["p"] for r in rows])
    for r, a in zip(rows, adj): r["p_holm"] = float(a)
    tests += rows
S["tests"] = tests
for name in ("ablation", "layoutB", "privacy", "coldstart"):
    rs = load(name); gg = collections.defaultdict(list)
    for x in rs:
        key = {"ablation": lambda x: x["method"] + ("|" + x.get("variant", "") if x.get("variant") else ""),
               "layoutB": lambda x: f'{x["cfg"]["N"]}|{x["method"]}',
               "privacy": lambda x: f'{x["sigma_dp"]}',
               "coldstart": lambda x: x["method"]}[name](x)
        gg[key].append(x)
    kk = keys + (["v5_conf_per_1k"] if name == "coldstart" else [])
    S[name] = {k: {m: agg(v, m) for m in kk if m in v[0]} for k, v in gg.items()}
    if name == "privacy":
        for k, v in gg.items(): S[name][k]["eps"] = v[0]["eps"]
sens = load("sensitivity"); gg = collections.defaultdict(list)
for x in sens:
    if "alpha" in x: gg[f'alpha|{x["method"]}|{x["alpha"]}'].append(x)
    elif "gfix" in x: gg[f'fixed|{x["gfix"]}'].append(x)
    elif "gamma" in x: gg[f'gamma|{x["gamma"]}'].append(x)
    elif "window" in x: gg[f'window|{x["window"]}'].append(x)
S["sensitivity"] = {k: {m: agg(v, m) for m in ("throughput", "conf_per_1k", "miscoverage", "guard_mean")} for k, v in gg.items()}
rob = load("robustness"); gg = collections.defaultdict(list)
for x in rob:
    for p in ("severity", "burst_rate", "n_humans", "drift"):
        if p in x: gg[f'{p}|{x[p]}|{x["method"]}'].append(x)
S["robustness"] = {k: {m: agg(v, m) for m in ("throughput", "conf_per_1k", "miscoverage", "stuck", "guard_mean")} for k, v in gg.items()}
# drift tests CONVOY vs StaticCP
for dr in ("conditional", "frequency"):
    a = sorted(gg[f"drift|{dr}|CONVOY"], key=lambda x: x["seed"]); b = sorted(gg[f"drift|{dr}|PIBT-StaticCP"], key=lambda x: x["seed"])
    for metric in ("conf_per_1k", "miscoverage", "throughput"):
        d = np.array([x[metric] - y[metric] for x, y in zip(a, b)])
        S.setdefault("drift_tests", []).append(dict(drift=dr, metric=metric, mean_diff=float(d.mean()), ci=boot_ci(d),
                                                    p=float(wilcoxon(d).pvalue), r=rank_biserial(d)))
# stricter target for pedestrian-leaver streams (paired with the main seeds)
pt = load("pedtarget")
def ped_rates(v):
    cf = np.array([x["conf_by_pair"] for x in v]); ho = np.array([x["ho_by_pair"] for x in v])
    return (1000 * cf[:, 4].sum(1) / np.maximum(ho[:, 4].sum(1), 1),
            1000 * cf[:, :4].sum((1, 2)) / np.maximum(ho[:, :4].sum((1, 2)), 1))
S["pedtarget"] = {}
base = sorted([x for x in pt if x["alpha_ped"] == 0.02], key=lambda x: x["seed"])
for ap in (0.02, 0.005, 0.002):
    v = sorted([x for x in pt if x["alpha_ped"] == ap], key=lambda x: x["seed"])
    pr, rr = ped_rates(v)
    d = {m: agg(v, m) for m in ("throughput", "conf_per_1k", "miscoverage", "guard_mean")}
    d["ped_conf_per_1k"] = dict(mean=float(pr.mean()), sd=float(pr.std(ddof=1)), n=len(pr))
    d["robot_conf_per_1k"] = dict(mean=float(rr.mean()), sd=float(rr.std(ddof=1)), n=len(rr))
    if ap != 0.02:
        dt = np.array([x["throughput"] - y["throughput"] for x, y in zip(v, base)])
        dp = pr - ped_rates(base)[0]
        d["test_throughput"] = dict(mean_diff=float(dt.mean()), ci=boot_ci(dt), p=float(wilcoxon(dt).pvalue), r=rank_biserial(dt))
        d["test_ped"] = dict(mean_diff=float(dp.mean()), ci=boot_ci(dp), p=float(wilcoxon(dp).pvalue), r=rank_biserial(dp))
    S["pedtarget"][str(ap)] = d
g1 = [x for x in load("main") if x["method"] == "PIBT-G1" and x["cfg"]["N"] == 120]
pr, rr = ped_rates(g1)
S["pedtarget"]["G1"] = dict(ped_conf_per_1k=dict(mean=float(pr.mean()), sd=float(pr.std(ddof=1)), n=len(pr)),
                            robot_conf_per_1k=dict(mean=float(rr.mean()), sd=float(rr.std(ddof=1)), n=len(rr)))
json.dump(S, open("summary.json", "w"), indent=1)
for t in tests:
    if t["N"] in (120,): print(t["baseline"], t["metric"], round(t["mean_diff"], 2), round(t["rel"], 3), [round(c, 2) for c in t["ci"]], f'{t["p_holm"]:.4f}', round(t["r"], 2))
print(S["drift_tests"])
