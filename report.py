"""Print the headline numbers of the manuscript from summary.json."""
import json
S = json.load(open("summary.json"))
def f(d, k, s=1.0, dig=1):
    return f'{d[k]["mean"] * s:.{dig}f}'
print("Main comparison at N = 120 (throughput tasks/h, conflicts per 1000 handovers, miscoverage %)")
for m in ["PIBT-G0", "PIBT-G1", "PIBT-G2", "PIBT-MargACI", "PIBT-StaticCP", "Resv-G1", "Resv-LSACI",
          "CONVOY-local", "CONVOY-central", "CONVOY"]:
    d = S["main"][f"120|{m}"]
    print(f"  {m:15s} {f(d, 'throughput', dig=0):>7s} {f(d, 'conf_per_1k', dig=2):>7s} {f(d, 'miscoverage', 100, 2):>6s}")
print("\nPaired tests at N = 120 (CONVOY minus baseline)")
for t in S["tests"]:
    if t["N"] == 120:
        print(f'  {t["baseline"]:15s} {t["metric"]:12s} diff {t["mean_diff"]:+9.2f}  rel {100 * t["rel"]:+6.1f}%  '
              f'CI [{t["ci"][0]:.2f}, {t["ci"][1]:.2f}]  Holm p {t["p_holm"]:.4f}  r {t["r"]:+.2f}')
print("\nDrift tests (CONVOY minus static split conformal)")
for t in S["drift_tests"]:
    print(f'  {t["drift"]:11s} {t["metric"]:12s} diff {t["mean_diff"]:+9.3f}  CI [{t["ci"][0]:.3f}, {t["ci"][1]:.3f}]  p {t["p"]:.4f}')
if "pedtarget" in S:
    print("\nPedestrian-leaver target")
    for k, d in S["pedtarget"].items():
        if "throughput" in d:
            print(f"  alpha_ped={k:6s} throughput {f(d, 'throughput', dig=0)}  pedestrian-leaver conflicts/1k {f(d, 'ped_conf_per_1k', dig=2)}")
