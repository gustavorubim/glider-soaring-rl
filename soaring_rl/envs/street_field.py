"""Independent transfer weather: wind-aligned clustered updrafts and compensating sink."""

import math

import numpy as np

from .thermal_model import ThermalField, _compute_total_lift_jit


class StreetField(ThermalField):
    """A periodic patch whose thermal placement is preferential along convective bands."""

    def organize(self, heading, rng):
        x0, y0, x1, y1 = self.bounds
        width, height = x1 - x0, y1 - y0
        # Select a periodic Fourier component approximately normal to the mean wind.
        # The requested spacing is a scenario variation, not a fitted climatology.
        spacing = rng.uniform(4200.0, 6800.0)
        angle = heading + rng.uniform(-0.19, 0.19)
        nx = int(np.rint(width * math.cos(angle) / spacing))
        ny = int(np.rint(-height * math.sin(angle) / spacing))
        if nx == ny == 0:
            nx = 1
        self.wave = (
            2 * math.pi * nx / width,
            2 * math.pi * ny / height,
            rng.uniform(0.0, 2 * math.pi),
        )
        self.contrast = rng.uniform(0.50, 0.78)
        self.amplitude = rng.uniform(0.12, 0.35)
        n = len(self.thermals)
        xs = []
        ys = []
        remaining = n
        while remaining:
            k = max(64, 2 * remaining)
            x = rng.uniform(x0, x1, k)
            y = rng.uniform(y0, y1, k)
            probability = (
                1 + self.contrast * np.cos(self.wave[0] * x + self.wave[1] * y + self.wave[2])
            ) / (1 + self.contrast)
            accepted = rng.random(k) < probability
            xs.extend(x[accepted][:remaining])
            ys.extend(y[accepted][:remaining])
            remaining = n - len(xs)
        self._thermal_x[:] = xs
        self._thermal_y[:] = ys
        for t, x, y in zip(self.thermals, xs, ys):
            t.x, t.y = x, y
        # Integral of the existing core, Gaussian skirt and compensating annulus.
        radial = (
            2
            * math.pi
            * (
                0.045
                + 0.21 * math.sqrt(math.pi / 8) * math.erf(math.sqrt(2))
                + 0.49 * (1 - math.exp(-2)) / 4
                - 0.2 * 2 / 3
            )
        )
        self.heights = np.arange(0.0, 3301.0, 75.0)
        z = self.heights[:, None]
        fraction = z / self._thermal_top_alt
        vertical = np.where(fraction < 0.4, 0.6 + fraction, np.maximum(0.0, (1 - fraction) / 0.6))
        near = self._thermal_base_alt * 0.1
        vertical = np.where(z < near, 0.3 * z / near, vertical)
        self.integrals = vertical * radial * self._thermal_radius**2 / (width * height)
        self.period = (width, height)
        self.refresh_sink()

    def refresh_sink(self):
        self.mean_profile = np.einsum("ij,j->i", self.integrals, self._thermal_strength, optimize=False)

    def get_lift(self, x, y, alt):
        if not self.thermals:
            return 0.0
        local = _compute_total_lift_jit(
            x,
            y,
            alt,
            self._thermal_x,
            self._thermal_y,
            self._thermal_radius,
            self._thermal_strength,
            self._thermal_base_alt,
            self._thermal_top_alt,
            self._thermal_active,
            *self.period,
        )
        # The broad roll component has zero horizontal mean. Remove the net mean
        # already contributed by the column profiles, including their own sink rings.
        roll = (
            self.amplitude
            * math.cos(self.wave[0] * x + self.wave[1] * y + self.wave[2])
            * max(0.0, 1 - abs(alt - 950.0) / 1550.0)
        )
        return local + roll - float(np.interp(alt, self.heights, self.mean_profile))
