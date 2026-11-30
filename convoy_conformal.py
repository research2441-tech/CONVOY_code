"""Guard-time calibration for spatio-temporal reservations.

A handover is the event in which a robot (the entrant) occupies a cell vacated by
another agent (the leaver: a robot of some vendor class, or a pedestrian). With
realised timing errors e_L and e_E (in plan steps) the physical order is violated when

    r = e_L - e_E - C0  >  Delta,

where Delta is the executed gap between the leaver's exit and the entrant's entry and
C0 is the clearance absorbed by the cell geometry. The executor enforces Delta >= G,
so any guard with P(r > G) <= alpha bounds the conflict probability by alpha.

Streams are indexed by (zone/edge node, leaver class, entrant class, latency bucket),
where the bucket is the leaver's last measured round-trip latency (< 60 ms, 60-300 ms,
> 300 ms). Sparse streams fall back to a cross-edge parent (leaver, entrant, bucket)
and then to a cross-vendor grandparent (bucket only). How the parent and grandparent
statistics are obtained is set by `share`:

    'none'    : no sharing; a sparse stream uses the conservative default guard
    'central' : raw scores of all edges pooled at a server (no privacy)
    'fed'     : each edge releases, once per round, the histogram of the scores it
                observed during that round only, optionally with Gaussian noise
                (sigma_dp > 0, differential privacy); the server only learns the sum over
                edges (secure aggregation) of the most recent releases and serves its
                quantiles
"""
import numpy as np

N_ZONES, N_LEAVER, N_ENTRANT, N_BUCKET = 4, 5, 4, 9   # bucket = 3 * b_leaver + b_entrant
G_MAX = 4.0
C0 = 0.25
HIST_EDGES = np.linspace(-2.0, 6.0, 81)           # 0.1-step score bins
ALL_KEYS = [(z, l, e, b) for z in range(N_ZONES) for l in range(N_LEAVER)
            for e in range(N_ENTRANT) for b in range(N_BUCKET)]


class GuardTable:
    """Fixed guard everywhere (k-robust style execution)."""
    name = "fixed"

    def __init__(self, g=1.0):
        self.G = np.full((N_ZONES, N_LEAVER, N_ENTRANT, N_BUCKET), float(g))
        self.n_miss = 0
        self.n_obs = 0

    def prepare(self, sim):
        pass

    def bucket_index(self, b_leaver, b_entrant):
        return b_leaver

    def value(self, zone, leaver, entrant, bucket):
        return self.G[zone, leaver, entrant, bucket]

    def observe(self, zone, leaver, entrant, bucket, r):
        self.n_miss += int(r > self.G[zone, leaver, entrant, bucket])
        self.n_obs += 1

    def end_step(self, t):
        pass


def conformal_quantile(scores, level):
    """Finite-sample conformal quantile: the ceil(level (n+1))-th smallest score."""
    if level >= 1.0:
        return float(scores.max()) + 1.0
    if level <= 0.0:
        return -np.inf
    n = len(scores)
    k = int(np.ceil(level * (n + 1))) - 1
    if k >= n:
        return float(scores.max()) + 1.0
    return float(np.partition(scores, k)[k])


def hist_quantile(counts, level):
    c = np.maximum(counts, 0.0)
    tot = c.sum()
    if tot < 1.0 or level >= 1.0:
        return np.inf
    cum = np.cumsum(c) / tot
    k = int(np.searchsorted(cum, level))
    return float(HIST_EDGES[min(k + 1, len(HIST_EDGES) - 1)])


class ACIGuard(GuardTable):
    """Adaptive conformal inference per stream with hierarchical sharing.

    bucketed=False : one stream per (zone, leaver, entrant); latency ignored.
    frozen_after   : quantiles fixed after that step (static split-conformal baseline).
    """
    name = "aci"

    def __init__(self, alpha=0.02, gamma=0.002, window=400, n_min=30, bucketed=True,
                 frozen_after=None, g_default=2.0, share="fed", sigma_dp=0.0,
                 round_len=25, keep_rounds=16, seed=0, pairwise=False, alpha_ped=None):
        super().__init__(g_default)
        self.alpha, self.gamma, self.window, self.n_min = alpha, gamma, window, n_min
        self.bucketed, self.frozen_after, self.frozen = bucketed, frozen_after, False
        self.pairwise = pairwise
        self.g_default, self.share, self.sigma_dp = float(g_default), share, sigma_dp
        self.round_len, self.keep_rounds = round_len, keep_rounds
        self.rng = np.random.default_rng(seed)
        shp = (N_ZONES, N_LEAVER, N_ENTRANT, N_BUCKET)
        self.buf = np.zeros(shp + (window,), np.float32)
        self.cnt = np.zeros(shp, np.int64)
        self.a = np.full(shp, alpha)
        # optional stricter target for streams whose leaver is a pedestrian (class 4)
        self.alpha_ped = alpha if alpha_ped is None else alpha_ped
        self.a[:, 4] = self.alpha_ped
        self.q = np.full(shp, np.inf)
        pshp = (N_LEAVER, N_ENTRANT, N_BUCKET)
        self.pbuf = np.zeros(pshp + (window,), np.float32)
        self.pcnt = np.zeros(pshp, np.int64)
        self.pq = np.full(pshp, np.inf)
        self.gbuf = np.zeros((N_BUCKET, window), np.float32)
        self.gcnt = np.zeros(N_BUCKET, np.int64)
        self.gq = np.full(N_BUCKET, np.inf)
        nb = len(HIST_EDGES) - 1
        self.round_hist = np.zeros((N_ZONES,) + pshp + (nb,))
        self.fed_releases = []
        self.fed_parent = np.zeros(pshp + (nb,))
        self.fed_n = np.zeros(pshp)
        self.fed_gn = np.zeros(N_BUCKET)
        self.releases = 0
        self.dirty = set()
        self.trace = []

    def bucket_index(self, b_leaver, b_entrant):
        return 3 * b_leaver + b_entrant if self.pairwise else b_leaver

    def _key(self, zone, leaver, entrant, bucket):
        return (zone, leaver, entrant, bucket if self.bucketed else 0)

    def _guard_from(self, key):
        z, l, e, b = key
        if self.cnt[key] >= self.n_min:
            return self.q[key]
        if self.share == "central":
            if self.pcnt[l, e, b] >= self.n_min:
                return self.pq[l, e, b]
            if self.gcnt[b] >= self.n_min and (l != 4 or self.alpha_ped == self.alpha):
                return self.gq[b]
        elif self.share == "fed":
            if self.fed_n[l, e, b] >= self.n_min:
                return self.pq[l, e, b]
            if self.fed_gn[b] >= self.n_min and (l != 4 or self.alpha_ped == self.alpha):
                return self.gq[b]
        return np.inf

    def _to_guard(self, q):
        if not np.isfinite(q):
            return self.g_default if q > 0 else 0.0
        return float(np.clip(q, 0.0, G_MAX))

    def value(self, zone, leaver, entrant, bucket):
        return self.G[self._key(zone, leaver, entrant, bucket)]

    def observe(self, zone, leaver, entrant, bucket, r):
        key = self._key(zone, leaver, entrant, bucket)
        self.n_miss += int(r > self.G[key])
        self.n_obs += 1
        if self.frozen:
            return
        z, l, e, b = key
        i = self.cnt[key] % self.window
        self.buf[key + (i,)] = r
        self.cnt[key] += 1
        if self.frozen_after is None:
            tgt = self.alpha_ped if l == 4 else self.alpha
            self.a[key] += self.gamma * (tgt - float(r > self.q[key]))
        if self.share == "central":
            j = self.pcnt[l, e, b] % self.window
            self.pbuf[l, e, b, j] = r; self.pcnt[l, e, b] += 1
            k = self.gcnt[b] % self.window
            self.gbuf[b, k] = r; self.gcnt[b] += 1
        elif self.share == "fed":
            h = int(np.clip(np.searchsorted(HIST_EDGES, r) - 1, 0, len(HIST_EDGES) - 2))
            self.round_hist[z, l, e, b, h] += 1.0
        self.dirty.add(key)

    def _fed_round(self):
        """Each edge releases its noisy round histogram; the server sums the releases
        of the last keep_rounds rounds. Every score is released exactly once."""
        noisy = self.round_hist
        if self.sigma_dp > 0:
            noisy = noisy + self.rng.normal(0, self.sigma_dp, self.round_hist.shape)
        self.fed_releases.append(noisy.sum(0))            # secure sum over edge nodes
        self.releases += 1
        if len(self.fed_releases) > self.keep_rounds:
            self.fed_releases.pop(0)
        # post-processing (no extra privacy cost): drop bins below 2 sigma of the
        # accumulated noise so that noise in empty bins does not inflate the tails
        acc = np.sum(self.fed_releases, 0)
        thr = 2.0 * self.sigma_dp * np.sqrt(len(self.fed_releases) * N_ZONES) if self.sigma_dp > 0 else 0.5
        self.fed_parent = np.where(acc > thr, acc, 0.0)
        grand = np.sum(acc, (0, 1))
        gthr = (2.0 * self.sigma_dp * np.sqrt(len(self.fed_releases) * N_ZONES * N_LEAVER * N_ENTRANT)
                if self.sigma_dp > 0 else 0.5)
        grand = np.where(grand > gthr, grand, 0.0)
        self.fed_n = np.maximum(self.fed_parent, 0).sum(-1)
        self.fed_gn = np.maximum(grand, 0).sum(-1)
        lvl = 1.0 - self.alpha
        for l in range(N_LEAVER):
            lv = 1.0 - (self.alpha_ped if l == 4 else self.alpha)
            for e in range(N_ENTRANT):
                for b in range(N_BUCKET):
                    self.pq[l, e, b] = hist_quantile(self.fed_parent[l, e, b], lv)
        for b in range(N_BUCKET):
            self.gq[b] = hist_quantile(grand[b], lvl)
        self.round_hist[:] = 0.0

    def _refresh_central(self):
        lvl = 1.0 - self.alpha
        for l in range(N_LEAVER):
            lv = 1.0 - (self.alpha_ped if l == 4 else self.alpha)
            for e in range(N_ENTRANT):
                for b in range(N_BUCKET):
                    n = min(self.pcnt[l, e, b], self.window)
                    if n > 0:
                        self.pq[l, e, b] = conformal_quantile(self.pbuf[l, e, b, :n], lv)
        for b in range(N_BUCKET):
            n = min(self.gcnt[b], self.window)
            if n > 0:
                self.gq[b] = conformal_quantile(self.gbuf[b, :n], lvl)

    def _refresh(self, key):
        n = min(self.cnt[key], self.window)
        if n > 0:
            self.q[key] = conformal_quantile(self.buf[key][:n], 1.0 - self.a[key])
        self.G[key] = self._to_guard(self._guard_from(key))
        if not self.bucketed:
            z, l, e, _ = key
            self.G[z, l, e, :] = self.G[key]

    def _all_keys(self):
        return [k for k in ALL_KEYS if self.bucketed or k[3] == 0]

    def end_step(self, t):
        if self.frozen:
            return
        if self.share in ("fed", "central") and (t + 1) % self.round_len == 0:
            self._fed_round() if self.share == "fed" else self._refresh_central()
            self.dirty.update(self._all_keys())
        if self.frozen_after is not None and t >= self.frozen_after:
            for key in self._all_keys():
                self._refresh(key)
            self.frozen = True
            return
        for key in self.dirty:
            self._refresh(key)
        self.dirty.clear()
        if t % 10 == 0:
            self.trace.append((t, float(np.mean(self.G)), self.n_miss / max(self.n_obs, 1)))

    def reset_class(self, cls):
        """Forget every stream that involves vendor class `cls` (cold start of a new
        vendor whose robots take over that class slot)."""
        self.cnt[:, cls] = 0; self.cnt[:, :, cls] = 0
        self.a[:, cls] = self.alpha; self.a[:, :, cls] = self.alpha
        self.q[:, cls] = np.inf; self.q[:, :, cls] = np.inf
        self.pcnt[cls] = 0; self.pcnt[:, cls] = 0
        self.pq[cls] = np.inf; self.pq[:, cls] = np.inf
        for rel in self.fed_releases:
            rel[cls] = 0; rel[:, cls] = 0
        self.fed_parent[cls] = 0; self.fed_parent[:, cls] = 0
        self.fed_n = np.maximum(self.fed_parent, 0).sum(-1)
        for key in self._all_keys():
            self._refresh(key)


def aci_long_run_bound(alpha1, gamma, T):
    """Deterministic bound on |mean miscoverage - alpha| after T updates of a stream."""
    return (max(alpha1, 1 - alpha1) + gamma) / (gamma * T)


def epsilon_per_score(sigma, delta=1e-5):
    """Each score enters exactly one released histogram (L2 sensitivity 1), so its
    privacy loss is that of one Gaussian mechanism: rho = 1 / (2 sigma^2) in zCDP."""
    if sigma <= 0:
        return float("inf")
    rho = 1.0 / (2 * sigma ** 2)
    return rho + 2 * np.sqrt(rho * np.log(1 / delta))
