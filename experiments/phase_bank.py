"""One-second adaptive bank response, driven only by cockpit data and the pilot's requests."""

import math

from roll_study import Control


class BankResponse:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.request = self.waypoint = None
        self.hot = self.turn = self.cylinder = 0
        self.strength = 0.0
        self.mode = "initial"
        self.weight = 1.0

    def target(self, request, bank, netto, gross, distance, waypoint):
        """Bank and request in degrees. Return filtered degrees. No speed filtering."""
        self.strength += 0.35 * (netto - self.strength)
        advancing = self.waypoint is not None and waypoint != self.waypoint
        self.waypoint = waypoint
        # Stay responsive around a cylinder, including roll-out onto the new leg.
        self.cylinder = 6 if advancing or distance < 950 else max(0, self.cylinder - 1)
        if self.strength > 0.65 or gross > 0.45:
            self.hot = 7
        else:
            self.hot = max(0, self.hot - 1)
        committed = (
            abs(request) >= 24
            and self.request is not None
            and request * self.request > 0
            and abs(self.request) >= 18
        )
        self.request = request
        self.turn = 4 if committed or abs(bank) >= 23 else max(0, self.turn - 1)
        if self.cylinder:
            mode, weight = "waypoint", 0.9
        elif self.turn and abs(bank) >= 18 and (abs(request) < 10 or request * bank < 0):
            mode, weight = "exit", 0.88
        elif self.turn and abs(bank) >= 23 and self.hot:
            mode, weight = "center", 0.70
        elif self.turn or (self.hot and abs(request) >= 16):
            mode, weight = "entry", 0.90
        elif self.hot or self.strength > 0.28:
            mode, weight = "search", 0.68
        else:
            mode, weight = "glide", 0.50
        self.mode = mode
        self.weight = weight if self.last is not None else 1.0
        self.last = request if self.last is None else self.last + weight * (request - self.last)
        return self.last


class PhaseControl(Control):
    def reset(self, **kwargs):
        self.response = BankResponse()
        return super().reset(**kwargs)

    def apply(self, cmd, guided):
        if guided:
            self.response.reset()
            return super().apply(cmd, True)
        if self.arm == "light":
            result = cmd.copy()
            if self.previous is not None:
                result[0] = 0.75 * cmd[0] + 0.25 * self.previous[0]
            self.previous = result.copy()
            return result
        if self.arm != "adaptive":
            return super().apply(cmd, False)
        e = self.unwrapped
        s, w = e.state, e.task.current_waypoint
        bank = self.response.target(
            float(cmd[0]) * 60,
            math.degrees(s.bank),
            e.sensed_lift,
            e.pilot_climb,
            math.hypot(w.x - s.x, w.y - s.y),
            e.task.current_waypoint_idx,
        )
        result = cmd.copy()
        result[0] = bank / 60
        return result
