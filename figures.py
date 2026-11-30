"""Publication figures (grayscale) generated from the *.json result files."""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = "."
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.linewidth": 0.7, "lines.linewidth": 1.1, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
K = "0.0"
STY = {  # method: (label, color, linestyle, marker)
    "CONVOY": ("CONVOY", "0.0", "-", "o"),
    "PIBT-StaticCP": ("Static split conformal", "0.35", ":", "D"),
    "PIBT-MargACI": ("Marginal ACI", "0.45", "--", "^"),
    "PIBT-G1": ("Fixed guard G = 1", "0.55", "-.", "s"),
    "PIBT-G2": ("Fixed guard G = 2", "0.7", (0, (5, 1)), "v"),
    "Resv-G1": ("Reservation arbitration", "0.25", (0, (1, 1)), "x"),
}


def load(n):
    return json.load(open(f"{n}.json"))


def ci95(v):
    v = np.asarray(v, float)
    return 2.262 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0


def box(ax, x, y, w, h, text, fs=7.2, lw=0.9, fill="white", bold=False, style="round,pad=0.012,rounding_size=0.015"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=style, linewidth=lw, edgecolor=K, facecolor=fill)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p0, p1, dashed=False, text=None, toff=(0, 0), fs=6.6, ha="center", rot=0):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=0.9, color=K,
                linestyle=(0, (4, 2.5)) if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=9))
    if text:
        mx, my = (p0[0] + p1[0]) / 2 + toff[0], (p0[1] + p1[1]) / 2 + toff[1]
        ax.text(mx, my, text, fontsize=fs, ha=ha, va="center", rotation=rot,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))


def fig_architecture():
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.set_xlim(-0.012, 1.012); ax.set_ylim(0, 1); ax.axis("off")
    # vendor silos
    ax.text(0.09, 0.965, "Vendor silos", ha="center", fontsize=7.6, fontweight="bold")
    vy = [0.78, 0.62, 0.46, 0.30]
    for i, y in enumerate(vy):
        box(ax, 0.01, y, 0.16, 0.12, f"Fleet manager V{i + 1}\n(VDA 5050)", fs=6.8)
    for y in vy:
        ax.plot([0.17, 0.215], [y + 0.06, y + 0.06], color=K, lw=0.9)
    ax.plot([0.215, 0.215], [vy[-1] + 0.06, vy[0] + 0.06], color=K, lw=0.9)
    arrow(ax, (0.215, 0.795), (0.30, 0.795))
    ax.text(0.2575, 0.815, "goals", fontsize=6.6, ha="center", va="bottom")
    # edge node frame and title outside the frame
    ax.add_patch(Rectangle((0.27, 0.22), 0.45, 0.70, fill=False, lw=1.0, ls=(0, (6, 3)), ec=K))
    ax.text(0.495, 0.945, "Zone edge node k (one per floor zone)", ha="center", fontsize=7.6, fontweight="bold")
    box(ax, 0.30, 0.73, 0.39, 0.13, "Lifelong planner\n(PIBT, pedestrian priority, outage halts)", fs=6.7)
    box(ax, 0.30, 0.50, 0.39, 0.13, "Guard-time executor\n(per-robot clocks on the plan graph)", fs=6.7)
    box(ax, 0.30, 0.27, 0.39, 0.14, "Latency-stratified ACI guard streams\n(zone, leaver, entrant, latency bucket)", fs=6.7)
    # planner -> executor
    arrow(ax, (0.495, 0.73), (0.495, 0.63))
    ax.text(0.505, 0.68, "plan step", fontsize=6.6, ha="left", va="center")
    # guards up, handover records down (dashed)
    arrow(ax, (0.42, 0.41), (0.42, 0.50))
    ax.text(0.41, 0.455, "guards G", fontsize=6.6, ha="right", va="center")
    arrow(ax, (0.58, 0.50), (0.58, 0.41), dashed=True)
    ax.text(0.59, 0.455, "handover\nrecords", fontsize=6.6, ha="left", va="center")
    # floor
    box(ax, 0.235, 0.02, 0.52, 0.10, "Shared floor: AGVs and AMRs of four vendors, pedestrians", fs=6.6)
    # commands routed along the left margin of the edge frame
    ax.plot([0.30, 0.285], [0.565, 0.565], color=K, lw=0.9)
    arrow(ax, (0.285, 0.565), (0.285, 0.12))
    ax.text(0.245, 0.31, "timed commands", fontsize=6.6, ha="center", va="center", rotation=90)
    # telemetry from the floor to the guard streams (dashed)
    arrow(ax, (0.60, 0.12), (0.60, 0.27), dashed=True)
    ax.text(0.61, 0.195, "timing deviations", fontsize=6.6, ha="left", va="center")
    # server
    box(ax, 0.79, 0.47, 0.20, 0.22, "Secure-aggregation\nserver\n(cross-edge and\ncross-vendor sums)", fs=6.7)
    ax.plot([0.69, 0.85], [0.36, 0.36], color=K, lw=0.9)
    arrow(ax, (0.85, 0.36), (0.85, 0.47))
    ax.text(0.842, 0.415, "round\nhistograms", fontsize=6.4, ha="right", va="center")
    ax.plot([0.95, 0.95], [0.47, 0.30], color=K, lw=0.9, ls=(0, (4, 2.5)))
    arrow(ax, (0.95, 0.30), (0.69, 0.30), dashed=True)
    ax.text(0.86, 0.275, "parent quantiles", fontsize=6.4, ha="center", va="top")
    fig.savefig(f"{OUT}/fig1_architecture.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_timing():
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    ax.set_xlim(0, 10); ax.set_ylim(-0.6, 6.4); ax.axis("off")
    yL, yE, h = 4.3, 1.5, 0.8
    xe, xi = 3.6, 6.0
    ax.add_patch(Rectangle((0.8, yL), xe - 0.8, h, fc="0.85", ec=K, lw=0.8))
    ax.add_patch(Rectangle((xi, yE), 3.3, h, fc="0.6", ec=K, lw=0.8))
    ax.text(0.15, yL + h / 2, "L", fontsize=8, va="center", fontweight="bold")
    ax.text(0.15, yE + h / 2, "E", fontsize=8, va="center", fontweight="bold")
    ax.text((0.8 + xe) / 2, yL + h / 2, "leaver holds c", fontsize=6.6, ha="center", va="center")
    ax.text(xi + 1.65, yE + h / 2, "entrant holds c", fontsize=6.6, ha="center", va="center")
    ax.plot([xe, xe], [0.5, 5.7], color=K, lw=0.7, ls=(0, (3, 2)))
    ax.plot([xi, xi], [0.5, 5.7], color=K, lw=0.7, ls=(0, (3, 2)))
    ax.text(xe - 0.1, 5.9, "planned exit $X$", fontsize=6.6, ha="right")
    ax.text(xi + 0.1, 5.9, r"planned entry $X+\Delta$", fontsize=6.6, ha="left")
    ax.annotate("", xy=(xe + 0.9, yL - 0.25), xytext=(xe, yL - 0.25), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=K, mutation_scale=7))
    ax.text(xe + 1.0, yL - 0.25, r"$e_L$", fontsize=7.2, va="center", ha="left")
    ax.annotate("", xy=(xi - 0.7, yE + h + 0.18), xytext=(xi, yE + h + 0.18), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=K, mutation_scale=7))
    ax.text(xi - 0.8, yE + h + 0.18, r"$e_E$", fontsize=7.2, va="center", ha="right")
    ax.annotate("", xy=(xi, 3.2), xytext=(xe, 3.2), arrowprops=dict(arrowstyle="<|-|>", lw=0.8, color=K, mutation_scale=7))
    ax.text((xe + xi) / 2, 3.33, r"$\Delta \geq G$", fontsize=7.2, ha="center", va="bottom")
    ax.plot([0.6, 9.5], [0.5, 0.5], color=K, lw=0.7)
    ax.annotate("", xy=(9.8, 0.5), xytext=(9.4, 0.5), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=K, mutation_scale=7))
    ax.text(9.8, 0.15, "time", fontsize=6.6, ha="right", va="top")
    ax.text(5.0, -0.45, r"conflict when $e_L - e_E - c_0 > \Delta$", fontsize=7.0, ha="center")
    fig.savefig(f"{OUT}/fig2_timing.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_frontier():
    r = load("sensitivity")
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    fx = collections.defaultdict(list)
    for x in r:
        if "gfix" in x: fx[x["gfix"]].append(x)
    gv = sorted(fx)
    ax.plot([np.mean([x["conf_per_1k"] for x in fx[g]]) for g in gv], [np.mean([x["throughput"] for x in fx[g]]) for g in gv],
            color="0.55", ls="-.", marker="s", ms=4, mfc="white", label="Fixed guard (G = 0 ... 3)")
    for m in ("PIBT-MargACI", "PIBT-StaticCP", "CONVOY"):
        d = collections.defaultdict(list)
        for x in r:
            if x.get("method") == m and "alpha" in x: d[x["alpha"]].append(x)
        al = sorted(d)
        lab, col, ls, mk = STY[m]
        ax.plot([np.mean([x["conf_per_1k"] for x in d[a]]) for a in al], [np.mean([x["throughput"] for x in d[a]]) for a in al],
                color=col, ls=ls, marker=mk, ms=4, mfc="white" if m != "CONVOY" else col, label=lab + r" ($\alpha$ sweep)")
    ax.set_xscale("log")
    ax.set_xlabel("Conflicts per 1000 handovers (log scale)")
    ax.set_ylabel("Throughput (tasks per hour)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.4, handlelength=2.6, columnspacing=1.0)
    fig.savefig(f"{OUT}/fig4_frontier.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_main():
    r = load("main")
    g = collections.defaultdict(list)
    for x in r: g[(x["cfg"]["N"], x["method"])].append(x)
    Ns = [60, 90, 120, 150]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.45))
    for m in ("PIBT-G1", "PIBT-G2", "PIBT-MargACI", "PIBT-StaticCP", "Resv-G1", "CONVOY"):
        lab, col, ls, mk = STY[m]
        for ax, k in zip(axs, ("throughput", "conf_per_1k")):
            mu = [np.mean([x[k] for x in g[(N, m)]]) for N in Ns]
            ci = [ci95([x[k] for x in g[(N, m)]]) for N in Ns]
            ax.errorbar(Ns, mu, yerr=ci, color=col, ls=ls, marker=mk, ms=4, capsize=2, lw=1.0, elinewidth=0.7,
                        mfc=col if m == "CONVOY" else "white", label=lab)
    axs[0].set_ylabel("Throughput (tasks per hour)"); axs[1].set_ylabel("Conflicts per 1000 handovers")
    axs[1].axhline(20, color="0.3", lw=0.7, ls=(0, (2, 2)))
    axs[1].text(151, 21.0, r"target $\alpha$", fontsize=6.4, ha="right", va="bottom")
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.set_xlabel("Fleet size (robots)"); ax.set_xticks(Ns)
        ax.text(-0.14, 1.02, t, transform=ax.transAxes, fontsize=8, fontweight="bold")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=6, fontsize=6.6, handlelength=2.4, columnspacing=1.1)
    fig.subplots_adjust(wspace=0.28, bottom=0.2)
    fig.savefig(f"{OUT}/fig3_main.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_timeseries():
    r = load("timeseries")
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.9), sharex=True)
    for m in ("CONVOY", "PIBT-StaticCP", "PIBT-G1"):
        lab, col, ls, mk = STY[m]
        runs = [x for x in r if x["method"] == m]
        rates, cums = [], []
        for x in runs:
            tl = np.array(x["timeline"], float)       # t, done, conflicts, handovers, meanG, bad, bursts
            t = tl[:, 0]; c = tl[:, 2]; hv = tl[:, 3]
            W = 15                                    # 150-step windows
            rate = (c[W:] - c[:-W]) / np.maximum(hv[W:] - hv[:-W], 1) * 1000
            rates.append(rate); cums.append((c / np.maximum(hv, 1) * 1000)[W:])
        tt = t[W:] * 0.5 / 60.0
        keep = t[W:] >= 200 + 10 * W
        axs[0].plot(tt[keep], np.mean(rates, 0)[keep], color=col, ls=ls, label=lab)
        axs[1].plot(tt[keep], np.mean(cums, 0)[keep], color=col, ls=ls, label=lab)
    for ax in axs:
        ax.axhline(20, color="0.3", lw=0.7, ls=(0, (2, 2)))
    axs[0].set_ylabel("Windowed conflicts\nper 1000 handovers")
    axs[1].set_ylabel("Cumulative conflicts\nper 1000 handovers")
    axs[1].set_xlabel("Elapsed time (min) under latency and localisation drift")
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.text(0.0, 1.04, t, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left")
    h, l = axs[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="0.3", lw=0.7, ls=(0, (2, 2)))); l.append(r"target $\alpha$")
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.55, -0.07), ncol=2, fontsize=6.4, handlelength=2.6)
    fig.subplots_adjust(hspace=0.15, bottom=0.17)
    fig.savefig(f"{OUT}/fig8_timeseries.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_robust():
    r = load("robustness")
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.5))
    cfgs = [("severity", [0.5, 1.0, 2.0, 3.0], "Link-degradation severity", ("CONVOY", "PIBT-StaticCP", "PIBT-MargACI", "PIBT-G1")),
            ("burst_rate", [0.0, 0.001, 0.002, 0.004], "Interference bursts per zone per step", ("CONVOY", "PIBT-StaticCP", "PIBT-G1")),
            ("n_humans", [0, 8, 16, 24], "Pedestrians on the floor", ("CONVOY", "PIBT-G1", "Resv-G1"))]
    for j, (p, vals, xl, meths) in enumerate(cfgs):
        for m in meths:
            lab, col, ls, mk = STY[m]
            for i, k in enumerate(("throughput", "conf_per_1k")):
                mu = [np.mean([x[k] for x in r if x.get(p) == v and x["method"] == m]) for v in vals]
                ci = [ci95([x[k] for x in r if x.get(p) == v and x["method"] == m]) for v in vals]
                axs[i, j].errorbar(range(len(vals)), mu, yerr=ci, color=col, ls=ls, marker=mk, ms=3.6, capsize=2,
                                   elinewidth=0.6, mfc=col if m == "CONVOY" else "white", label=lab)
        for i in range(2):
            axs[i, j].set_xticks(range(len(vals)))
            axs[i, j].set_xticklabels([("%g" % v) for v in vals])
        axs[1, j].set_xlabel(xl)
        axs[1, j].axhline(20, color="0.3", lw=0.6, ls=(0, (2, 2)))
    axs[0, 0].set_ylabel("Throughput\n(tasks per hour)")
    axs[1, 0].set_ylabel("Conflicts per\n1000 handovers")
    for idx, ax in enumerate(axs.flat):
        ax.text(0.0, 1.05, "(%s)" % "abcdef"[idx], transform=ax.transAxes, fontsize=8, fontweight="bold", ha="left")
    hs, ls_ = [], []
    for ax in axs[0]:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in ls_: hs.append(hh); ls_.append(ll)
    fig.legend(hs, ls_, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=5, fontsize=6.6, handlelength=2.4)
    fig.subplots_adjust(wspace=0.34, hspace=0.42, bottom=0.17)
    fig.savefig(f"{OUT}/fig7_robustness.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_deadlock():
    r = load("main"); a = load("ablation")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.35))
    Ns = [60, 90, 120, 150]
    w = 0.36
    for i, (m, hatch, lab) in enumerate([("CONVOY", "", "PIBT core (CONVOY)"), ("Resv-G1", "////", "Reservation arbitration")]):
        mu = [np.mean([x["stuck"] for x in r if x["method"] == m and x["cfg"]["N"] == N]) for N in Ns]
        ci = [ci95([x["stuck"] for x in r if x["method"] == m and x["cfg"]["N"] == N]) for N in Ns]
        axs[0].bar(np.arange(4) + (i - 0.5) * w, mu, w, yerr=ci, color="white" if hatch else "0.35", edgecolor=K,
                   hatch=hatch, lw=0.7, capsize=2, error_kw=dict(lw=0.6), label=lab)
    axs[0].set_yscale("log"); axs[0].set_ylim(0.08, 2e4); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(Ns)
    axs[0].set_xlabel("Fleet size (robots)"); axs[0].set_ylabel("Waits of 30+ steps per episode")
    axs[0].legend(loc="upper left", fontsize=6.6, ncol=1)
    groups = [("PIBT core\n(CONVOY)", [x for x in a if x["method"] == "CONVOY" and not x.get("variant")]),
              ("Reservation\narbitration", [x for x in a if x["method"] == "Resv-LSACI"]),
              ("PIBT without\npedestrian priority", [x for x in a if x.get("variant") == "no-yield"])]
    data = [[x["max_wait"] * 0.5 for x in g] for _, g in groups]
    bp = axs[1].boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color=K, lw=1.0))
    for patch, f in zip(bp["boxes"], ("0.35", "white", "0.8")):
        patch.set_facecolor(f); patch.set_edgecolor(K)
    axs[1].set_xticks([1, 2, 3]); axs[1].set_xticklabels([g[0] for g in groups], fontsize=6.6)
    axs[1].set_yscale("log"); axs[1].set_ylabel("Longest ongoing wait\nat episode end (s)")
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.text(-0.14, 1.02, t, transform=ax.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(wspace=0.42)
    fig.savefig(f"{OUT}/fig5_deadlock.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_share_privacy():
    cs = load("coldstart"); pv = load("privacy")
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
    names = [("CONVOY", "Federated", "0.35", ""), ("CONVOY-central", "Central", "white", "////"),
             ("CONVOY-local", "Local only", "white", "....")]
    for j, k in enumerate(("throughput", "v5_conf_per_1k")):
        for i, (m, lab, f, h) in enumerate(names):
            v = [x[k] for x in cs if x["method"] == m]
            axs[j].bar(i, np.mean(v), 0.6, yerr=ci95(v), color=f, hatch=h, edgecolor=K, lw=0.7, capsize=2, error_kw=dict(lw=0.6))
        axs[j].set_xticks(range(3)); axs[j].set_xticklabels([n[1] for n in names], fontsize=6.6)
    axs[0].set_ylabel("Throughput (tasks per hour)")
    axs[0].set_ylim(5000, 8700)
    axs[1].set_ylabel("Conflicts per 1000 handovers\nwith a new-vendor entrant")
    sig = sorted({x["sigma_dp"] for x in pv})
    eps = [pv[[x["sigma_dp"] for x in pv].index(s)]["eps"] for s in sig]
    xs = list(range(len(sig)))
    mis = [np.mean([x["miscoverage"] for x in pv if x["sigma_dp"] == s]) * 100 for s in sig]
    mci = [ci95([x["miscoverage"] for x in pv if x["sigma_dp"] == s]) * 100 for s in sig]
    axs[2].errorbar(xs, mis, yerr=mci, color=K, marker="o", ms=4, capsize=2, elinewidth=0.6)
    axs[2].axhline(2.0, color="0.3", lw=0.7, ls=(0, (2, 2)))
    axs[2].set_xticks(xs); axs[2].set_xticklabels(["none"] + ["%.1f" % e for e in eps[1:]], fontsize=6.6)
    axs[2].set_xlabel(r"Privacy budget $\varepsilon$ per score")
    axs[2].set_ylabel("Guard miscoverage (%)")
    axs[2].text(-0.1, 2.015, r"target $\alpha$", fontsize=6.4, ha="left", va="bottom")
    for ax, t in zip(axs, ("(a)", "(b)", "(c)")):
        ax.text(-0.22, 1.02, t, transform=ax.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(f"{OUT}/fig10_sharing_privacy.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_sensitivity():
    r = load("sensitivity")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, p, xl in ((axs[0], "gamma", r"ACI step size $\gamma$"), (axs[1], "window", "Score window W")):
        vals = sorted({x[p] for x in r if p in x})
        tp = [np.mean([x["throughput"] for x in r if x.get(p) == v]) for v in vals]
        tci = [ci95([x["throughput"] for x in r if x.get(p) == v]) for v in vals]
        mc = [np.mean([x["miscoverage"] for x in r if x.get(p) == v]) * 100 for v in vals]
        ax.errorbar(range(len(vals)), tp, yerr=tci, color=K, marker="o", ms=4, capsize=2, elinewidth=0.6, label="Throughput")
        ax.set_xticks(range(len(vals))); ax.set_xticklabels(["%g" % v for v in vals]); ax.set_xlabel(xl)
        ax.set_ylabel("Throughput (tasks per hour)")
        ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
        ax2.plot(range(len(vals)), mc, color="0.5", ls="--", marker="s", ms=4, mfc="white", label="Miscoverage")
        ax2.set_ylim(0, 2.6); ax2.set_ylabel("Miscoverage (%)")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.text(-0.17, 1.02, t, transform=ax.transAxes, fontsize=8, fontweight="bold")
    fig.legend(h1 + h2, ["Throughput (left axis)", "Miscoverage (right axis)"], loc="lower center",
               bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=6.6)
    fig.subplots_adjust(wspace=0.55, bottom=0.22)
    fig.savefig(f"{OUT}/fig6_sensitivity.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_scores():
    """Score tails and applied guards by latency bucket (validation seeds 700-701, N=120)."""
    from convoy_sim import Sim, Config
    from convoy_conformal import ACIGuard
    rec = []

    class Rec(ACIGuard):
        def observe(self, zone, leaver, entrant, bucket, r):
            rec.append((leaver, bucket, r, float(self.G[self._key(zone, leaver, entrant, bucket)])))
            super().observe(zone, leaver, entrant, bucket, r)
    for s in (700, 701):
        Sim(Config(N=120), guard=Rec(), seed=s).run()
    a = np.array(rec)
    json.dump(a.tolist(), open("score_records.json", "w"))
    groups = [("Latency < 60 ms", (a[:, 0] < 4) & (a[:, 1] == 0), "-", "0.0"),
              ("60–300 ms", (a[:, 0] < 4) & (a[:, 1] == 1), "--", "0.35"),
              ("> 300 ms", (a[:, 0] < 4) & (a[:, 1] == 2), "-.", "0.55"),
              ("Pedestrian leaver", a[:, 0] == 4, ":", "0.2")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
    g = np.linspace(-1.0, 4.0, 401)
    for lab, m, ls, col in groups:
        r = a[m, 2]
        surv = [(r > x).mean() for x in g]
        axs[0].plot(g, np.maximum(surv, 1e-5), ls=ls, color=col, label=lab)
    axs[0].axhline(0.02, color="0.4", lw=0.7, ls=(0, (2, 2)))
    axs[0].text(3.95, 0.026, r"$\alpha=0.02$", fontsize=6.6, ha="right", va="bottom")
    axs[0].set_yscale("log"); axs[0].set_ylim(1e-4, 1.2)
    axs[0].set_xlabel("Guard g (plan steps)"); axs[0].set_ylabel(r"Score tail $\Pr[r>g]$")
    data = [a[m & (np.arange(len(a)) >= 0), 3] for _, m, _, _ in groups]
    bp = axs[1].boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1.0))
    for patch, f in zip(bp["boxes"], ("0.3", "0.6", "white", "0.85")):
        patch.set_facecolor(f); patch.set_edgecolor("k")
    axs[1].set_xticks([1, 2, 3, 4])
    axs[1].set_xticklabels(["< 60 ms", "60–300 ms", "> 300 ms", "Pedestrian"], fontsize=6.6)
    axs[1].set_xlabel("Leaver latency bucket at the previous step")
    axs[1].set_ylabel("Applied guard (plan steps)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.6, bbox_to_anchor=(0.5, -0.06))
    for ax, t in zip(axs, ("(a)", "(b)")):
        ax.text(-0.16, 1.03, t, transform=ax.transAxes, fontsize=8, fontweight="bold")
    fig.subplots_adjust(wspace=0.35, bottom=0.27)
    fig.savefig(f"{OUT}/fig9_scores.png", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    out = {}
    for lab, m, _, _ in groups:
        r, gg = a[m, 2], a[m, 3]
        out[lab] = dict(share=float(m.mean()), q98=float(np.quantile(r, 0.98)), med=float(np.median(r)),
                        p_gt1=float((r > 1).mean()), g_med=float(np.median(gg)), g_mean=float(gg.mean()),
                        mis=float((r > gg).mean()))
    json.dump(out, open("score_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    fig_architecture(); fig_timing(); fig_frontier(); fig_main(); fig_timeseries()
    fig_robust(); fig_deadlock(); fig_share_privacy(); fig_sensitivity(); fig_scores()
    print(sorted(f for f in os.listdir(OUT) if f.endswith('.png')))
