"""A full-episode objective with no positive payoff on failed tasks."""

import math

import gymnasium as gym

from overnight.audit import AuditedFlight


def utility(audit, clearance_weight=0.0):
    if audit["outcome"] != "finished":
        return -1.0
    slack = max(0.0, 1.0 - audit["seconds"] / audit["limit"])
    payoff = 1.0 + 0.25 * slack + 0.25 * audit["safe"]
    if clearance_weight:
        payoff -= clearance_weight * min(1.0, audit["low_s"] / 180.0)
    return payoff


class MissionReward(gym.Wrapper):
    def __init__(self, env, mode, clearance_weight=0.0):
        if mode not in ("terminal", "potential"):
            raise ValueError(mode)
        if not 0.0 <= clearance_weight <= 0.75:
            raise ValueError("clearance weight must be between 0 and 0.75")
        super().__init__(AuditedFlight(env))
        self.dense = mode == "potential"
        self.clearance_weight = clearance_weight

    def potential(self):
        if not self.dense:
            return 0.0
        e = self.unwrapped
        s = e.state
        # A bounded transform of pilot-observable energy height and remaining course.
        height = (
            e.pilot_altitude
            - e.min_altitude
            + (s.airspeed**2 - e.glider.V_BEST_LD**2) / (2.0 * e.glider.G)
        )
        distance = e.task.distance_to_go(s.x, s.y)
        return 0.5 * math.tanh(min(0.0, (32.0 * height - distance) / 35000.0))

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.start_phi = self.last_phi = self.potential()
        self.paid = self.terminal_payoff = 0.0
        return obs, info

    def step(self, action):
        obs, _, term, trunc, info = self.env.step(action)
        end = term or trunc
        phi = 0.0 if end else self.potential()
        payoff = utility(info["audit"], self.clearance_weight) if end else 0.0
        reward = payoff + phi - self.last_phi
        self.paid += reward
        self.last_phi = phi
        if end and abs(self.paid + self.start_phi - payoff) > 1e-8:
            raise ValueError("episode return did not telescope to audited mission payoff")
        info["reward_terms"] = {"mission": payoff, "potential": phi - self.start_phi}
        info["episode_reward"] = self.paid
        return obs, reward, term, trunc, info
