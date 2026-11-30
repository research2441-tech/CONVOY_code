"""Priority rules used by the planners: the age rule of PIBT and the hand-weighted
linear score of the reference edge-federated controller (reservation baseline)."""
import numpy as np


def age_priority(sim):
    """PIBT priority: steps since the current goal was assigned, plus a fixed
    agent-specific tie-breaker in [0, 1)."""
    return sim.eta + sim.tiebreak


def hand_priority(sim, b=(1.0, 2.0, 1.5, 0.5)):
    """Linear arbitration score of the reference controller: estimated extra delay
    (wait streak), urgency (task age over nominal length), local congestion and a
    fairness penalty on repeated precedence."""
    g = sim.g
    occ = np.zeros(g.V, np.int32); occ[sim.pos] = 1
    nbc = g.nb[sim.pos, 1:]
    cong = np.where(nbc >= 0, occ[np.maximum(nbc, 0)], 0).sum(1)
    urg = sim.eta / (g.dist[sim.goal, sim.start_leg] + 5.0)
    return (b[0] * sim.wait + b[1] * urg + b[2] * cong - b[3] * sim.wins / 10.0
            + 1e-3 * sim.tiebreak)
