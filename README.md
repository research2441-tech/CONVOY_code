# CONVOY

Code, results and figures for the manuscript **"CONVOY: Latency-Stratified Conformal Guard Times with Cross-Vendor Federated Calibration for Lifelong Coordination of Mixed AGV–AMR Fleets."**

CONVOY leaves a lifelong PIBT planner unchanged and puts the whole safety margin into execution timing. Each cell handover between a leaving agent and an entering robot yields a timing score. Latency-stratified adaptive conformal inference (ACI) turns the scores of each stream into a guard time. A stream is keyed by zone, leaver class, entrant class and the leaver's last measured latency bucket.

Streams with too few scores borrow quantiles from cross-edge and cross-vendor parents. A server builds these parents by secure summation of per-round score histograms, so raw vendor telemetry stays at its edge node.

All files sit in one flat folder. Every script reads and writes in the current directory.

## Quick start

```bash
pip install -r requirements.txt
python experiments.py full     # all experiments, about 15 min on 2 CPU cores ("quick" uses about 1/3 of the seeds)
python stats.py                # writes summary.json (Wilcoxon, Holm, rank-biserial, bootstrap CI)
python figures.py              # writes fig1 ... fig10 (numbered as in the paper)
python report.py               # prints the headline numbers
```

You can also open `CONVOY_Colab.ipynb` in Google Colab (free CPU runtime) and run all cells.

The shipped `*.json` files are the exact results reported in the paper. Running `python stats.py` on them reproduces `summary.json` bit for bit.

## Files

| File | Content |
|---|---|
| `convoy_map.py` | Warehouse floor graphs: layout A (675 cells) and layout B (706 cells), zones, pick and drop cells, all-pairs distances |
| `convoy_sim.py` | Lifelong mixed-fleet simulator, which includes: <ul><li>Gilbert–Elliott links with AR(1) log-latency</li><li>interference bursts and localisation noise</li><li>pedestrians and outage halts</li><li>PIBT and greedy reservation planners</li><li>temporal-plan-graph execution with guard times</li><li>handover-level conflict accounting</li></ul> |
| `convoy_conformal.py` | Fixed guards and the ACI guard. The ACI guard covers: <ul><li>latency-stratified streams</li><li>hierarchical fallback</li><li>federated, central and local sharing</li><li>Gaussian differential privacy</li><li>an optional pedestrian target</li></ul> |
| `convoy_policy.py` | Age-based PIBT priority and the hand-weighted arbitration score of the reservation baseline |
| `experiments.py` | All experiments. Writes `main.json`, `ablation.json`, `sensitivity.json`, `robustness.json`, `layoutB.json`, `pedtarget.json`, `privacy.json`, `timeseries.json` and `coldstart.json` |
| `stats.py` | Aggregates and statistical tests, written to `summary.json` |
| `figures.py` | Grayscale publication figures `fig1_architecture.png` … `fig10_sharing_privacy.png`. Also writes `score_records.json` and `score_summary.json` |
| `report.py`, `analyze.py` | Text summaries |
| `CONVOY_Colab.ipynb` | Self-contained notebook that writes all modules and runs the pipeline |

## Seeds

The seed ranges do not overlap, so the seeds used for tuning are never used for testing:

* 700–705: hyper-parameter selection and sensitivity
* 500–509: main comparison and pedestrian target
* 600–609: ablation
* 800–805 and 850–857: robustness and drift
* 900–907: layout B
* 950–957: privacy
* 1000–1007: cold start

## Citation

Please cite the manuscript once it is published. The archived release DOI (Zenodo) will be added here.

## License

MIT (see `LICENSE`).
