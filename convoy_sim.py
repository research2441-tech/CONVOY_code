"""Lifelong mixed-fleet simulator with vendor-specific wireless timing errors,
pedestrians, handover-level conflict accounting and pluggable planners/guards."""
import time
import numpy as np
from convoy_map import FloorGraph
from convoy_conformal import GuardTable, N_LEAVER, C0
from convoy_policy import age_priority, hand_priority

STEP_S = 0.5            # seconds per planning step (1 cell = 0.5 m at 1 m/s)
HUMAN_CLS = 4

# vendor link and localisation profiles (latency medians in ms)
VENDORS = {
    0: dict(name="V1 heavy AGV, private 5G", mG=25, mB=450, sG=0.5, sB=0.7, pgb=0.004, pbg=0.10, loc=0.06, bias=0.05),
    1: dict(name="V2 AMR, Wi-Fi 6", mG=12, mB=800, sG=0.6, sB=0.7, pgb=0.008, pbg=0.06, loc=0.10, bias=0.00),
    2: dict(name="V3 AMR, private 5G", mG=8, mB=250, sG=0.4, sB=0.6, pgb=0.003, pbg=0.15, loc=0.08, bias=0.02),
    3: dict(name="V4 tugger, Wi-Fi 5", mG=30, mB=1100, sG=0.6, sB=0.8, pgb=0.006, pbg=0.05, loc=0.12, bias=0.10),
    4: dict(name="V5 unseen AMR, LTE", mG=40, mB=900, sG=0.6, sB=0.8, pgb=0.010, pbg=0.06, loc=0.15, bias=0.08),
}
HUMAN = dict(sigma=0.35, rho=0.8, pause=0.25)
ZONE_BASE = np.array([1.0, 1.0, 2.0, 1.0])     # zone 2: metal racking, worse propagation


class Config:
    def __init__(self, **kw):
        self.layout = "A"
        self.N = 120
        self.mix = (0.30, 0.30, 0.25, 0.15)          # vendor shares
        self.vendor_ids = (0, 1, 2, 3)               # profile used by each class slot
        self.n_humans = 8
        self.T = 1000
        self.warmup = 200
        self.home_bias = 0.7
        self.severity = 1.0                          # multiplies P(good->bad)
        self.severity_ramp = None                    # (start, end): linear drift over T
        self.lat_ramp = None                         # (start, end) multiplier on latency medians
        self.loc_ramp = None                         # (start, end) multiplier on localisation noise
        self.yield_humans = True                     # pedestrians act as top priority
        self.burst_rate = 1 / 500.0                  # interference bursts per zone per step
        self.burst_len = (150, 300)
        self.burst_mult = 6.0
        self.outage_ms = 1500.0
        self.planner = "pibt"                        # pibt | greedy
        self.priority = "age"                        # age | hand
        self.lat_rho = 0.8                           # AR(1) of log-latency within a link state
        self.burst_lat = 1.5                         # latency inflation in bad state during bursts
        self.stuck_len = 30
        self.__dict__.update(kw)


class Sim:
    def __init__(self, cfg, guard=None, seed=0, graph=None):
        self.cfg = cfg
        # independent random streams (common random numbers across policies):
        # links, per-robot task sequences, pedestrians and planner tie-breaking
        ss = np.random.SeedSequence(seed)
        r_init, r_link, r_hum, r_plan, r_task = ss.spawn(5)
        self.rng = np.random.default_rng(r_init)
        self.rng_link = np.random.default_rng(r_link)
        self.rng_hum = np.random.default_rng(r_hum)
        self.rng_plan = np.random.default_rng(r_plan)
        self.rng_task = [np.random.default_rng(x) for x in r_task.spawn(cfg.N)]
        self.g = graph if graph is not None else FloorGraph(cfg.layout)
        g = self.g
        self.guard = guard if guard is not None else GuardTable(1)
        N = cfg.N
        rng = self.rng
        counts = np.floor(np.array(cfg.mix) * N).astype(int)
        counts[0] += N - counts.sum()
        cls = np.repeat(np.arange(4), counts)
        self.cls = cls
        self.N = N
        self.prof = [VENDORS[cfg.vendor_ids[c]] for c in range(4)]
        free = rng.permutation(g.V)
        self.pos = free[:N].copy()
        self.hpos = free[N:N + cfg.n_humans].copy()
        self.hgoal = rng.choice(g.V, cfg.n_humans)
        self.leg = np.zeros(N, bool)                  # False: heading to pick, True: to drop
        self.goal = np.array([self._new_pick(i) for i in range(N)])
        self.start_leg = self.pos.copy()
        self.eta = np.zeros(N)
        self.wait = np.zeros(N)
        self.wins = np.zeros(N)
        self.tiebreak = rng.random(N)
        # link state
        self.bad = np.zeros(N, bool)
        self.zlat = rng.standard_normal(N)
        self.lat = np.zeros(N)
        self.lat_hist = np.zeros((N, 4))             # measured latency at t-1 ... t-4 (ms)
        self.loc = np.zeros(N)
        self.loc_mult = rng.uniform(0.7, 1.5, N)     # per-robot localisation quality
        self.bucket = np.zeros(N, int)
        self.herr = np.zeros(cfg.n_humans)
        self.hblock = np.zeros(cfg.n_humans, int)
        self.burst_until = np.full(4, -1)
        # per-cell occupancy bookkeeping
        self.agent_at = -np.ones(g.V, int)
        self.agent_at[self.pos] = np.arange(N)
        self.agent_at[self.hpos] = -2
        self.X = np.full(g.V, -np.inf)
        self.S = np.zeros(N)
        self.Sh = np.zeros(cfg.n_humans)
        self.S_assign = np.zeros(N)
        self.M_warm = 0.0
        self.slack = []
        self.lv_cls = np.zeros(g.V, int)
        self.lv_err = np.zeros(g.V)
        self.lv_bucket = np.zeros(g.V, int)
        self.t = 0
        # metrics
        self.done = 0
        self.done_by_cls = np.zeros(4, int)
        self.service = []
        self.handovers = 0
        self.conflicts = 0
        self.conf_by_pair = np.zeros((N_LEAVER, 4), int)
        self.ho_by_pair = np.zeros((N_LEAVER, 4), int)
        self.stuck_events = 0
        self.stuck_flag = np.zeros(N, bool)
        self.max_eta = 0.0
        self.plan_time = 0.0
        self.outage_steps = 0
        self.guard_used = []
        self.timeline = []

    # ------------------------------------------------------------------ tasks
    def _new_pick(self, i):
        g, rng = self.g, self.rng_task[i]
        z = self.cfg.vendor_ids[self.cls[i]] % 4
        if rng.random() < self.cfg.home_bias:
            return rng.choice(g.picks_by_zone[z])
        return rng.choice(g.picks)

    def _new_goal(self, i):
        if self.leg[i]:            # was going to drop -> new pick
            self.leg[i] = False
            return self._new_pick(i)
        self.leg[i] = True
        return self.rng_task[i].choice(self.g.drops)

    # ------------------------------------------------------------------ links
    def _update_links(self):
        cfg, rng, g = self.cfg, self.rng_link, self.g
        t = self.t
        # interference bursts per zone
        for z in range(4):
            if self.burst_until[z] < t and rng.random() < cfg.burst_rate:
                self.burst_until[z] = t + rng.integers(*cfg.burst_len)
        zmult = ZONE_BASE * np.where(self.burst_until >= t, cfg.burst_mult, 1.0)
        zr = g.zone[self.pos]
        sev = cfg.severity
        if cfg.severity_ramp is not None:
            s0, s1 = cfg.severity_ramp
            sev = s0 + (s1 - s0) * min(t / max(cfg.T - 1, 1), 1.0)
        self.sev_now = sev
        frac = min(t / max(cfg.T - 1, 1), 1.0)
        lat_m = 1.0 if cfg.lat_ramp is None else cfg.lat_ramp[0] + (cfg.lat_ramp[1] - cfg.lat_ramp[0]) * frac
        loc_m = 1.0 if cfg.loc_ramp is None else cfg.loc_ramp[0] + (cfg.loc_ramp[1] - cfg.loc_ramp[0]) * frac
        pgb = np.array([p["pgb"] for p in self.prof])[self.cls] * zmult[zr] * sev
        pbg = np.array([p["pbg"] for p in self.prof])[self.cls]
        u = rng.random(self.N)
        was_bad = self.bad
        self.bad = np.where(self.bad, u > pbg, u < np.minimum(pgb, 0.9))
        mG = np.array([p["mG"] for p in self.prof])[self.cls]
        mB = np.array([p["mB"] for p in self.prof])[self.cls]
        sG = np.array([p["sG"] for p in self.prof])[self.cls]
        sB = np.array([p["sB"] for p in self.prof])[self.cls]
        # log-latency follows an AR(1) process inside a link state and restarts on a switch
        xi = rng.standard_normal(self.N)
        rho = cfg.lat_rho
        self.zlat = np.where(was_bad == self.bad, rho * self.zlat + np.sqrt(1 - rho ** 2) * xi, xi)
        inburst = (self.burst_until >= t)[zr]
        mB_eff = mB * np.where(inburst, cfg.burst_lat, 1.0) * lat_m
        mG = mG * lat_m
        self.lat_hist = np.concatenate([self.lat[:, None], self.lat_hist[:, :-1]], 1)
        self.lat = np.where(self.bad, mB_eff * np.exp(sB * self.zlat), mG * np.exp(sG * self.zlat))
        loc = np.array([p["loc"] for p in self.prof])[self.cls] * self.loc_mult * loc_m
        self.loc = 0.7 * self.loc + np.sqrt(1 - 0.49) * loc * rng.standard_normal(self.N)
        bias = np.array([p["bias"] for p in self.prof])[self.cls]
        self.err = self.lat / 1000.0 / STEP_S + self.loc + bias
        # the edge only sees latency measured up to the previous step
        self.bucket = np.digitize(self.lat_hist[:, 0], [60.0, 300.0])
        self.halted = self.lat > cfg.outage_ms
        hs = HUMAN["sigma"]
        self.herr = HUMAN["rho"] * self.herr + np.sqrt(1 - HUMAN["rho"] ** 2) * hs * self.rng_hum.standard_normal(len(self.herr))

    # ------------------------------------------------------------------ humans
    def _human_moves(self, occ_next):
        """Pedestrians walk to random goals, pause at random, never enter a cell held
        by a robot, and step aside to any free neighbour after two blocked steps."""
        g, rng = self.g, self.rng_hum
        hnext = self.hpos.copy()
        taken = set()
        for k in range(len(self.hpos)):
            v = self.hpos[k]
            if v == self.hgoal[k]:
                self.hgoal[k] = rng.integers(g.V)
            if rng.random() < HUMAN["pause"]:
                continue
            nbs = [u for u in g.nb[v, 1:] if u >= 0 and self.agent_at[u] == -1 and u not in taken]
            if not nbs:
                self.hblock[k] += 1
                continue
            nbs.sort(key=lambda u: (g.dist[self.hgoal[k], u], rng.random()))
            u = nbs[0]
            if g.dist[self.hgoal[k], u] < g.dist[self.hgoal[k], v] or self.hblock[k] >= 2:
                if self.hblock[k] >= 2 and g.dist[self.hgoal[k], u] >= g.dist[self.hgoal[k], v]:
                    u = nbs[rng.integers(len(nbs))]
                    self.hgoal[k] = rng.integers(g.V)
                hnext[k] = u
                taken.add(u)
                self.hblock[k] = 0
            else:
                self.hblock[k] += 1
        for k in range(len(self.hpos)):
            occ_next[hnext[k]] = -2
        return hnext

    # ------------------------------------------------------------------ planners
    def _pibt(self, order, occ_next, hnext):
        """Priority inheritance with backtracking over one plan step. Guards are not
        enforced here; they act on execution timing (see _execute)."""
        g, rng = self.g, self.rng_plan
        nxt = -np.ones(self.N, int)
        for a in np.where(self.halted)[0]:
            nxt[a] = self.pos[a]; occ_next[self.pos[a]] = a
        dist, nb, pos, goal = g.dist, g.nb, self.pos, self.goal
        agent_at = self.agent_at

        def rec(a, pcell):
            cands = [u for u in nb[pos[a]] if u >= 0]
            jit = rng.random(len(cands))
            cands = [u for _, _, u in sorted(zip([dist[goal[a], u] for u in cands], jit, cands))]
            for c in cands:
                if occ_next[c] != -1 or c == pcell:
                    continue
                k = agent_at[c]
                nxt[a] = c; occ_next[c] = a
                if k >= 0 and k != a and nxt[k] == -1:
                    if rec(k, pos[a]):
                        return True
                    continue
                return True
            nxt[a] = pos[a]; occ_next[pos[a]] = a
            return False

        self._yield_to_humans(nxt, occ_next, hnext, lambda k, hc: rec(k, hc))
        for a in order:
            if nxt[a] == -1:
                rec(a, -1)
        return nxt

    def _yield_to_humans(self, nxt, occ_next, hnext, push):
        """A pedestrian blocked for two steps acts as the top-priority agent: an
        adjacent robot is pushed away and the person steps in."""
        g = self.g
        if not self.cfg.yield_humans:
            return
        for k in range(len(self.hpos)):
            v = self.hpos[k]
            if hnext[k] != v or self.hblock[k] < 2:
                continue
            nbs = [u for u in g.nb[v, 1:] if u >= 0]
            self.rng_hum.shuffle(nbs)
            nbs.sort(key=lambda u: g.dist[self.hgoal[k], u])
            for u in nbs:
                r = self.agent_at[u]
                if r < 0 or nxt[r] != -1 or occ_next[u] != -1:
                    continue
                occ_next[u] = -2
                if push(r, v) and nxt[r] != u:
                    occ_next[u] = -2
                    occ_next[v] = -1
                    hnext[k] = u
                    self.hblock[k] = 0
                    break
                if occ_next[u] == -2:
                    occ_next[u] = -1

    def _greedy(self, order, occ_next, hnext):
        """Reservation-based edge arbitration without priority inheritance: in priority
        order each robot reserves the free neighbour that brings it closer to its goal,
        otherwise it waits; after 20 blocked steps it may step back (recovery)."""
        g, rng = self.g, self.rng_plan
        nxt = -np.ones(self.N, int)
        for a in np.where(self.halted)[0]:
            nxt[a] = self.pos[a]; occ_next[self.pos[a]] = a

        def step_aside(r, hc):
            p = self.pos[r]
            for c in g.nb[p, 1:]:
                if c >= 0 and c != hc and occ_next[c] == -1 and self.agent_at[c] == -1:
                    nxt[r] = c; occ_next[c] = r
                    return True
            nxt[r] = p; occ_next[p] = r
            return False
        self._yield_to_humans(nxt, occ_next, hnext, step_aside)
        for a in order:
            if nxt[a] != -1:
                continue
            p = self.pos[a]
            dcur = g.dist[self.goal[a], p]
            cands = [u for u in g.nb[p, 1:] if u >= 0]
            rng.shuffle(cands)
            cands.sort(key=lambda u: g.dist[self.goal[a], u])
            chosen = p
            for c in cands:
                if g.dist[self.goal[a], c] > dcur and self.wait[a] < 20:
                    break
                if occ_next[c] != -1:
                    continue
                k = self.agent_at[c]
                if k >= 0 and (nxt[k] == -1 or nxt[k] == p):
                    continue
                if k == -2:
                    continue
                chosen = c
                break
            nxt[a] = chosen; occ_next[chosen] = a
            if chosen != p:
                self.wins[a] += 1
        return nxt

    # ------------------------------------------------------------------ step
    def step(self):
        cfg, g = self.cfg, self.g
        self._update_links()
        self.outage_steps += int(self.halted.sum())
        self.guard.prepare(self)
        occ_next = -np.ones(g.V, int)
        hnext = self._human_moves(occ_next)
        t0 = time.perf_counter()
        if cfg.priority == "hand":
            p = hand_priority(self)
        else:
            p = age_priority(self)
        order = np.argsort(-p, kind="stable")
        if cfg.planner == "greedy":
            nxt = self._greedy(order, occ_next, hnext)
        else:
            nxt = self._pibt(order, occ_next, hnext)
        self.plan_time += time.perf_counter() - t0
        self._apply(nxt, hnext)

    def _apply(self, nxt, hnext):
        """Advance one plan step and execute it on per-agent clocks (temporal plan
        graph semantics): a move ends at max(own clock + 1, exit time of the previous
        occupant of the target cell + guard); a robot that waits (blocked or halted by a
        link outage) also advances its clock by one step."""
        g, t = self.g, self.t
        moved = nxt != self.pos
        hmoved = hnext != self.hpos
        count = t >= self.cfg.warmup
        S, Sh = self.S, self.Sh
        newS = S + 1.0                     # a plan step lasts at least one step period
        newSh = Sh + 1.0
        hidx = {int(self.hpos[k]): k for k in range(len(self.hpos))}
        memo_r, memo_h = {}, {}
        visiting = set()
        handovers = []

        def leader(c):
            k = self.agent_at[c]
            if k >= 0 and moved[k]:
                return ("r", k)
            if k == -2:
                h = hidx[int(c)]
                if hmoved[h]:
                    return ("h", h)
            return None

        def exit_info(c):
            ld = leader(c)
            if ld is None:
                return self.X[c], self.lv_cls[c], self.lv_err[c], self.lv_bucket[c], 0.0
            kind, k = ld
            if kind == "r":
                return time_r(k), self.cls[k], self.err[k], self.bucket[k], 0.0
            return time_h(k), HUMAN_CLS, self.herr[k], 0, 0.0

        def time_r(a):
            if a in memo_r:
                return memo_r[a]
            base = S[a] + 1.0
            if ("r", a) in visiting:
                return base
            visiting.add(("r", a))
            c = nxt[a]
            Xc, lc, le, b, _ = exit_info(c)
            val = base
            if np.isfinite(Xc):
                b = self.guard.bucket_index(b, self.bucket[a])
                G = float(self.guard.value(g.zone[c], lc, self.cls[a], b))
                val = max(base, Xc + G)
                handovers.append((a, c, lc, le, b, val - Xc, G))
            visiting.discard(("r", a))
            memo_r[a] = val
            return val

        def time_h(h):
            if h in memo_h:
                return memo_h[h]
            base = Sh[h] + 1.0
            if ("h", h) in visiting:
                return base
            visiting.add(("h", h))
            Xc = exit_info(hnext[h])[0]
            val = max(base, Xc) if np.isfinite(Xc) else base
            visiting.discard(("h", h))
            memo_h[h] = val
            return val

        for a in np.where(moved)[0]:
            newS[a] = time_r(a)
        for h in np.where(hmoved)[0]:
            newSh[h] = time_h(h)
        # handover accounting and guard calibration
        for (a, c, lc, le, b, delta, G) in handovers:
            if delta > 8.0:
                continue
            r = le - self.err[a] - C0
            z = g.zone[c]
            self.guard.observe(z, lc, self.cls[a], b, r)
            if count:
                self.handovers += 1
                self.ho_by_pair[lc, self.cls[a]] += 1
                self.guard_used.append(G)
                self.slack.append(delta)
                if r > delta:
                    self.conflicts += 1
                    self.conf_by_pair[lc, self.cls[a]] += 1
        new_at = -np.ones(g.V, int)
        new_at[nxt] = np.arange(self.N)
        new_at[hnext] = -2
        for a in np.where(moved)[0]:
            c = self.pos[a]
            if new_at[c] == -1:
                self.X[c] = newS[a]
                self.lv_cls[c] = self.cls[a]
                self.lv_err[c] = self.err[a]
                self.lv_bucket[c] = self.bucket[a]
        for k in np.where(hmoved)[0]:
            c = self.hpos[k]
            if new_at[c] == -1:
                self.X[c] = newSh[k]
                self.lv_cls[c] = HUMAN_CLS
                self.lv_err[c] = self.herr[k]
                self.lv_bucket[c] = 0
        self.S, self.Sh = newS, newSh
        self.pos = nxt
        self.hpos = hnext
        self.agent_at = new_at
        # waiting is counted only while a robot is reachable (outage halts excluded)
        self.wait = np.where(moved, 0, np.where(self.halted, self.wait, self.wait + 1))
        self.eta += 1
        stuck = self.wait >= self.cfg.stuck_len
        if count:
            self.stuck_events += int((stuck & ~self.stuck_flag).sum())
            self.max_eta = max(self.max_eta, float(self.eta.max()))
        self.stuck_flag = stuck
        arrived = np.where(self.pos == self.goal)[0]
        for i in arrived:
            if count:
                self.done += 1
                self.done_by_cls[self.cls[i]] += 1
                self.service.append(self.S[i] - self.S_assign[i])
            self.start_leg[i] = self.pos[i]
            self.goal[i] = self._new_goal(i)
            self.eta[i] = 0
            self.S_assign[i] = self.S[i]
        self.guard.end_step(t)
        self.t += 1
        if self.t == self.cfg.warmup:
            self.M_warm = float(self.S.mean())

    def run(self, T=None, record=False):
        T = T if T is not None else self.cfg.T
        for _ in range(T):
            self.step()
            if record and self.t % 10 == 0:
                self.timeline.append((self.t, self.done, self.conflicts, self.handovers,
                                      float(np.mean(self.guard.G)), int(self.bad.sum()),
                                      int((self.burst_until >= self.t).sum())))
        return self.metrics()

    def metrics(self):
        steps = float(self.S.mean()) - self.M_warm         # fleet execution clock after warm-up
        hours = steps * STEP_S / 3600.0
        sv = np.array(self.service) if self.service else np.array([np.nan])
        return dict(throughput=self.done / hours,
                    done=int(self.done),
                    done_by_cls=self.done_by_cls.tolist(),
                    conflicts=int(self.conflicts),
                    handovers=int(self.handovers),
                    conf_per_1k=1000.0 * self.conflicts / max(self.handovers, 1),
                    conf_per_h=self.conflicts / hours,
                    stuck=int(self.stuck_events),
                    service_mean=float(np.nanmean(sv)) * STEP_S,
                    service_p95=float(np.nanpercentile(sv, 95)) * STEP_S,
                    max_age=self.max_eta,
                    stretch=steps / max(self.cfg.T - self.cfg.warmup, 1),
                    slack_mean=float(np.mean(self.slack)) if self.slack else 0.0,
                    guard_mean=float(np.mean(self.guard_used)) if self.guard_used else 0.0,
                    miscoverage=self.guard.n_miss / max(self.guard.n_obs, 1),
                    plan_ms=1000.0 * self.plan_time / self.cfg.T,
                    outage_frac=self.outage_steps / (self.N * self.cfg.T),
                    conf_by_pair=self.conf_by_pair.tolist(),
                    ho_by_pair=self.ho_by_pair.tolist())
