"""Warehouse floor graph, zones, pick/drop locations and all-pairs distances."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def warehouse_grid(layout="A"):
    """Return a boolean obstacle grid.

    Layout A: 25 x 41 floor, 2 x 5 shelf blocks, single-lane horizontal aisles and
    two-lane vertical aisles (training and main evaluation layout).
    Layout B: 29 x 37 floor, 3 x 4 shelf blocks with irregular spacing and a
    central cross-dock (unseen layout for generalization tests).
    """
    if layout == "A":
        H, W = 25, 41
        obs = np.zeros((H, W), bool)
        for r0 in range(2, H - 2, 3):
            for c0 in range(4, W - 4, 7):
                obs[r0:r0 + 2, c0:c0 + 5] = True
    elif layout == "B":
        H, W = 29, 38
        obs = np.zeros((H, W), bool)
        r0s = [2, 6, 10, 17, 21, 25]
        for r0 in r0s:
            for c0 in range(3, W - 4, 6):
                if r0 + 3 <= H - 1:
                    obs[r0:r0 + 3, c0:c0 + 4] = True
        obs[13:16, :] = False           # cross-dock band
        obs[:, 17:20] = False           # central spine
    else:
        raise ValueError(layout)
    return obs


class FloorGraph:
    def __init__(self, layout="A"):
        obs = warehouse_grid(layout)
        self.layout = layout
        self.H, self.W = obs.shape
        self.obs = obs
        cells = np.argwhere(~obs)
        self.V = len(cells)
        self.rc = cells                                   # (V,2) row, col
        idx = -np.ones(obs.shape, int)
        idx[cells[:, 0], cells[:, 1]] = np.arange(self.V)
        self.idx = idx
        # neighbour table: column 0 = stay, then 4-connected moves (-1 = none)
        nb = -np.ones((self.V, 5), int)
        nb[:, 0] = np.arange(self.V)
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        for v, (r, c) in enumerate(cells):
            for k, (dr, dc) in enumerate(moves):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.H and 0 <= cc < self.W and not obs[rr, cc]:
                    nb[v, k + 1] = idx[rr, cc]
        self.nb = nb
        self.deg = (nb[:, 1:] >= 0).sum(1)
        rows, cols = [], []
        for v in range(self.V):
            for u in nb[v, 1:]:
                if u >= 0:
                    rows.append(v); cols.append(u)
        A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.V, self.V))
        D = shortest_path(A, unweighted=True, directed=False)
        self.dist = D.astype(np.int32)
        self.diam = int(D.max())
        # zones: four quadrants (one edge node each)
        rmid, cmid = self.H / 2.0, self.W / 2.0
        self.zone = ((cells[:, 0] >= rmid).astype(int) * 2 + (cells[:, 1] >= cmid).astype(int))
        # pick locations: free cells touching a shelf; drop stations: left/right border column
        touch = np.zeros(self.V, bool)
        for v, (r, c) in enumerate(cells):
            for dr, dc in moves:
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.H and 0 <= cc < self.W and obs[rr, cc]:
                    touch[v] = True
        self.picks = np.where(touch)[0]
        self.drops = np.where((cells[:, 1] == 0) | (cells[:, 1] == self.W - 1))[0]
        self.picks_by_zone = [self.picks[self.zone[self.picks] == z] for z in range(4)]

    def summary(self):
        return dict(layout=self.layout, H=self.H, W=self.W, V=self.V, diam=self.diam,
                    picks=len(self.picks), drops=len(self.drops),
                    min_deg=int(self.deg.min()), mean_deg=float(self.deg.mean()))
