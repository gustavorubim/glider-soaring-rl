"""Controlled errors in the simulated optical feed. No changes to the aircraft or atmosphere."""

import numpy as np
from numba import njit
from world_thermal_route import BINS, expose
from world_visual_sensor import Camera, relative

from soaring_rl.world import flight as f

CLEAN, SPARSE, STALE, FALSE, MIXED = range(5)
MODES = dict(clean=CLEAN, sparse=SPARSE, stale=STALE, false=FALSE, mixed=MIXED)
# Randomize entire training flights. Pilots do not get this variable.
TRAIN = (CLEAN, CLEAN, CLEAN, CLEAN, SPARSE, STALE, FALSE, MIXED, MIXED, MIXED)
LAG = 3  # additional 20-second exposures
SHIFT = (18347.0, -12391.0)


@njit(cache=True)
def distort(ids, mode, pending, pose, decoys, rng, outage, history, positions):
    """Called at capture. Swap into the delivery slot only after the extra lag."""
    for row, i in enumerate(ids):
        m = mode[i]
        if m == CLEAN:
            continue
        if m == MIXED and outage[i] == 0 and f.rnd(rng, i) < 0.04:
            outage[i] = 6
        for j in range(BINS):
            if m == FALSE or (m == MIXED and f.rnd(rng, i) < 0.5):
                pending[i, j] = decoys[row, j]
            if (m == SPARSE or m == MIXED) and f.rnd(rng, i) < 0.5:
                pending[i, j] = 0
        if outage[i] > 0:
            pending[i] = 0
            outage[i] -= 1
        if m == STALE or m == MIXED:
            old = history[i, 0].copy()
            origin = positions[i, 0].copy()
            for k in range(1, LAG):
                history[i, k - 1] = history[i, k]
                positions[i, k - 1] = positions[i, k]
            history[i, -1] = pending[i]
            positions[i, -1] = pose[i]
            pending[i] = old
            pose[i] = origin


class Optics(Camera):
    """Inject errors before delivery. All displayed coordinates use the capture-time GPS pose."""

    def __init__(self, n, scene):
        super().__init__(n)
        self.scene = scene
        self.mode = np.full(n, MODES[scene] if scene != "train" else CLEAN, int)
        self.outage = np.zeros(n, int)
        self.errors = np.zeros(n, np.uint64)
        self.other = np.zeros(n, np.uint64)
        self.history = np.zeros((n, LAG, BINS, 4))
        self.positions = np.zeros((n, LAG, 3))

    def reset(self, ended):
        super().reset(ended)
        for a in (self.history, self.positions, self.outage, self.errors, self.other):
            a[ended] = 0

    def read(self, flt, obs):
        if self.scene == "clean":
            return super().read(flt, obs)
        for i in np.flatnonzero(self.tick == 0):
            if flt.names[i] is None:
                continue
            seed = int(flt.names[i]["seed"])
            self.errors[i] = (seed * 982451653 + 1093) % (1 << 62)
            self.other[i] = (seed * 413158523 + 1501) % (1 << 62)
            if self.scene == "train":
                self.mode[i] = TRAIN[((seed * 2654435761) % (1 << 32)) * len(TRAIN) >> 32]
        due = np.flatnonzero((self.tick % 2 == 0) & (obs[:, 9] > 0))
        # The existing camera first delivers the previous exposure and then queues the next.
        clouds = super().read(flt, obs)
        if len(due):
            decoys = np.zeros((len(due), BINS, 4))
            loc = np.flatnonzero((self.mode[due] == FALSE) | (self.mode[due] == MIXED))
            if len(loc):
                # Render another part of the thermal field with identical conditions overhead.
                # Only a private render copy is displaced. Keep the glider and its random stream intact.
                displaced = flt.st.copy()
                displaced[:, f.S_DX] += SHIFT[0]
                displaced[:, f.S_DY] += SHIFT[1]
                decoys[loc] = expose(
                    due[loc], displaced, flt.pr, flt.sky, flt.book.W, self.other, 5000.0
                )
            distort(
                due,
                self.mode,
                self.pending,
                self.pose,
                decoys,
                self.errors,
                self.outage,
                self.history,
                self.positions,
            )
        stale = (self.mode == STALE) | (self.mode == MIXED)
        if stale.any():
            # The parent clock already advanced. Age at delivery is 70 or 80 seconds.
            age = (self.tick[stale] % 2 + 1 + 2 * LAG) * 10
            clouds[stale] = relative(
                self.frame[stale], self.origin[stale], age, flt.st[stale], flt.course()[stale]
            )
        return clouds
