"""Large-eddy simulation of the convective boundary layer on the GPU, driven by a forecast.

Solves the Boussinesq equations on a staggered grid: second-order momentum transport, third-order
upwind heat and moisture, Smagorinsky mixing, surface heating over a patchy land map and an exact
pressure projection (Fourier sideways, eigenmodes upwards). The frame drifts with the mean wind.
Cloud is diagnosed where moist air reaches saturation, without latent heating.
"""


import numpy as np
import torch

G = 9.81
CP = 1005.0


class LES:
    def __init__(self, n=256, dx=100.0, nz=64, zi=1500.0, heat=250.0, moist=120.0, t0=300.0, lcl=1200.0,
                 wind=None, land=None, seed=0, lapse=0.005, jump=3.0, device="cuda", patchy=0.35):  # fmt: skip
        self.n, self.dx, self.nz, self.dev = n, dx, nz, device
        self.dz = max(25.0, 1.55 * zi / nz)
        self.z = (torch.arange(nz, device=device) + 0.5) * self.dz
        self.t0, self.zi, self.lcl = t0, zi, lcl
        self.hf = heat / (1.15 * CP)
        self.qf = moist / (1.15 * 2.5e6)
        g = torch.Generator(device=device).manual_seed(seed)
        z = self.z[:, None, None]
        # Start from a mixed layer a little below the forecast depth, capped by an inversion.
        base = 0.82 * zi
        th = torch.where(z < base, torch.zeros_like(z), jump * ((z - base) / 150).clamp(max=1) + lapse * (z - base).clamp(min=0))
        self.th = th.expand(nz, n, n).clone()
        # Moisture that condenses at the requested lifted level.
        qs = self.saturation(torch.tensor(lcl, device=device), torch.tensor(0.0, device=device))
        self.q = (torch.where(z < base, torch.ones_like(z), (1 - (z - base) / 900).clamp(min=0.25)) * qs).expand(nz, n, n).clone()
        self.th[:8] += 0.15 * torch.randn(8, n, n, generator=g, device=device)
        prof = wind if wind is not None else (lambda h: (np.zeros_like(h), np.zeros_like(h)))
        ub, vb = prof(self.z.cpu().numpy())
        k = self.z.cpu().numpy() < zi
        self.frame = (float(np.mean(ub[k])), float(np.mean(vb[k])))
        self.ub = torch.tensor(ub - self.frame[0], dtype=torch.float32, device=device)[:, None, None]
        self.vb = torch.tensor(vb - self.frame[1], dtype=torch.float32, device=device)[:, None, None]
        self.u = self.ub.expand(nz, n, n).clone()
        self.v = self.vb.expand(nz, n, n).clone()
        self.w = torch.zeros(nz + 1, n, n, device=device)
        self.land = None if land is None else torch.tensor(land, dtype=torch.float32, device=device)
        self.patchy = patchy
        kx = 2 * torch.pi * torch.fft.rfftfreq(n, device=device)
        ky = 2 * torch.pi * torch.fft.fftfreq(n, device=device)
        lh = -(2 - 2 * torch.cos(kx))[None] / dx**2 - (2 - 2 * torch.cos(ky))[:, None] / dx**2
        a = torch.zeros(nz, nz, dtype=torch.float64)
        for i in range(nz):
            for j in (i - 1, i + 1):
                if 0 <= j < nz:
                    a[i, j] += 1
                    a[i, i] -= 1
        lam, vec = torch.linalg.eigh(a / self.dz**2)
        self.vec = vec.float().to(device)
        d = lam.float().to(device)[:, None, None] + lh
        d[-1, 0, 0] = 1.0
        self.inv = 1.0 / d
        self.inv[-1, 0, 0] = 0.0
        self.time = 0.0
        self.sponge = (((self.z - 1.25 * zi) / (0.3 * zi)).clamp(0, 1) ** 2)[:, None, None] / 60.0

    def saturation(self, h, th):
        temp = self.t0 + th - G / CP * h
        p = 1.0e5 * torch.exp(-h / 8400)
        es = 611.2 * torch.exp(17.67 * (temp - 273.15) / (temp - 29.65))
        return 0.622 * es / p

    def cloud(self):
        """Fraction of columns and the mask where air is saturated."""
        z = self.z[:, None, None]
        wet = self.q > self.saturation(z, self.th)
        return wet.any(0)

    @staticmethod
    def right(a):
        return torch.roll(a, -1, 2)

    @staticmethod
    def north(a):
        return torch.roll(a, -1, 1)

    @staticmethod
    def left(a):
        return torch.roll(a, 1, 2)

    @staticmethod
    def south(a):
        return torch.roll(a, 1, 1)

    def flux3(self, c, vel, dim):
        """Third-order upwind value on the lower face times the face velocity."""
        a, b = torch.roll(c, 2, dim), torch.roll(c, 1, dim)
        d = torch.roll(c, -1, dim)
        return vel * (7 * (b + c) - (a + d)) / 12 - vel.abs() * (3 * (c - b) - (d - a)) / 12

    def scalar(self, c, km, u, v, w, src):
        dx, dz = self.dx, self.dz
        fx = self.flux3(c, u, 2) - 0.5 * (km + self.left(km)) * 3.0 * (c - self.left(c)) / dx
        fy = self.flux3(c, v, 1) - 0.5 * (km + self.south(km)) * 3.0 * (c - self.south(c)) / dx
        fz = torch.zeros_like(w)
        up = torch.cat((c[:1], c, c[-1:]), 0)
        a, b, e, d = up[:-3], up[1:-2], up[2:-1], up[3:]
        ww = w[1:-1]
        fz[1:-1] = ww * (7 * (b + e) - (a + d)) / 12 - ww.abs() * (3 * (e - b) - (d - a)) / 12
        fz[1:-1] -= 0.5 * (km[1:] + km[:-1]) * 3.0 * (c[1:] - c[:-1]) / dz
        fz[0] = src
        return -(self.right(fx) - fx) / dx - (self.north(fy) - fy) / dx - (fz[1:] - fz[:-1]) / dz

    def momentum(self, u, v, w, km):
        dx, dz = self.dx, self.dz
        L, S = self.left, self.south
        # u equation
        uc = 0.5 * (u + self.right(u))
        fx = uc * uc - 2 * km * (self.right(u) - u) / dx
        ve = 0.5 * (v + L(v))
        ue = 0.5 * (u + S(u))
        ke = 0.25 * (km + L(km) + S(km) + L(S(km)))
        sxy = (u - S(u)) / dx + (v - L(v)) / dx
        fy = ve * ue - ke * sxy
        du = -(fx - L(fx)) / dx - (self.north(fy) - fy) / dx
        vc = 0.5 * (v + self.north(v))
        gy = vc * vc - 2 * km * (self.north(v) - v) / dx
        dv = -(gy - S(gy)) / dx - (self.right(fy) - fy) / dx
        # vertical transport of u and v
        kz = torch.zeros_like(w)
        kz[1:-1] = 0.5 * (km[1:] + km[:-1])
        for c, d, sh in ((u, du, L), (v, dv, S)):
            wf = 0.5 * (w + sh(w))
            kk = 0.5 * (kz + sh(kz))
            f = torch.zeros_like(w)
            horizontal = (w - sh(w)) / dx
            f[1:-1] = wf[1:-1] * 0.5 * (c[1:] + c[:-1]) - kk[1:-1] * ((c[1:] - c[:-1]) / dz + horizontal[1:-1])
            d -= (f[1:] - f[:-1]) / dz
        # surface drag
        sp = torch.sqrt((u[0] + self.frame[0]) ** 2 + (v[0] + self.frame[1]) ** 2 + 0.5)
        du[0] -= 0.006 * sp * (u[0] + self.frame[0]) / dz
        dv[0] -= 0.006 * sp * (v[0] + self.frame[1]) / dz
        # w equation on inner faces
        wi = w[1:-1]
        uf = 0.5 * (u[1:] + u[:-1])
        vf = 0.5 * (v[1:] + v[:-1])
        kf = kz[1:-1]
        fx = uf * 0.5 * (wi + L(wi)) - 0.5 * (kf + L(kf)) * ((wi - L(wi)) / dx + (u[1:] - u[:-1]) / dz)
        fy = vf * 0.5 * (wi + S(wi)) - 0.5 * (kf + S(kf)) * ((wi - S(wi)) / dx + (v[1:] - v[:-1]) / dz)
        wc = 0.5 * (w[1:] + w[:-1])
        fz = wc * wc - 2 * km * (w[1:] - w[:-1]) / dz
        dw = torch.zeros_like(w)
        dw[1:-1] = -(self.right(fx) - fx) / dx - (self.north(fy) - fy) / dx - (fz[1:] - fz[:-1]) / dz
        return du, dv, dw

    def viscosity(self, u, v, w, th):
        dx, dz = self.dx, self.dz
        uc, vc, wc = 0.5 * (u + self.right(u)), 0.5 * (v + self.north(v)), 0.5 * (w[1:] + w[:-1])

        def dzz(c):
            o = torch.zeros_like(c)
            o[1:-1] = (c[2:] - c[:-2]) / (2 * dz)
            o[0], o[-1] = (c[1] - c[0]) / dz, (c[-1] - c[-2]) / dz
            return o

        def dxx(c):
            return (self.right(c) - self.left(c)) / (2 * dx)

        def dyy(c):
            return (self.north(c) - self.south(c)) / (2 * dx)

        s2 = 2 * (((self.right(u) - u) / dx) ** 2 + ((self.north(v) - v) / dx) ** 2 + ((w[1:] - w[:-1]) / dz) ** 2)
        s2 = s2 + (dyy(uc) + dxx(vc)) ** 2 + (dzz(uc) + dxx(wc)) ** 2 + (dzz(vc) + dyy(wc)) ** 2
        n2 = G / self.t0 * dzz(th)
        size = (dx * dx * dz) ** (1 / 3)
        mix = 1 / (1 / (0.17 * size) ** 2 + 1 / (0.4 * (self.z[:, None, None] + 0.1)) ** 2)
        return (mix * torch.sqrt((s2 - 3.0 * n2).clamp(min=0.0))).clamp(max=0.12 * dz * dz)

    def project(self, u, v, w, dt):
        div = (self.right(u) - u) / self.dx + (self.north(v) - v) / self.dx + (w[1:] - w[:-1]) / self.dz
        h = torch.fft.rfft2(div / dt)
        h = torch.einsum("kz,zyx->kyx", self.vec.T.to(h.dtype), h) * self.inv
        p = torch.fft.irfft2(torch.einsum("zk,kyx->zyx", self.vec.to(h.dtype), h), s=(self.n, self.n))
        u -= dt * (p - self.left(p)) / self.dx
        v -= dt * (p - self.south(p)) / self.dx
        w[1:-1] -= dt * (p[1:] - p[:-1]) / self.dz

    @torch.no_grad()
    def step(self, dt):
        u0, v0, w0, t0, q0 = self.u, self.v, self.w, self.th, self.q
        u, v, w, th, q = u0, v0, w0, t0, q0
        heat = torch.ones((self.n, self.n), device=self.dev)
        if self.land is not None:
            # The land slides past underneath the drifting frame.
            sx = int(round(self.frame[0] * self.time / self.dx)) % self.n
            sy = int(round(self.frame[1] * self.time / self.dx)) % self.n
            heat = 1 + self.patchy * torch.roll(self.land, (-sy, -sx), (0, 1))
        for frac in (1 / 3, 1 / 2, 1.0):
            h = dt * frac
            km = self.viscosity(u, v, w, th)
            du, dv, dw = self.momentum(u, v, w, km)
            anom = th - th.mean((1, 2), keepdim=True)
            dw[1:-1] += G / self.t0 * 0.5 * (anom[1:] + anom[:-1])
            # Hold the mean wind to the forecast, and calm the air under the lid.
            du += (self.ub - u.mean((1, 2), keepdim=True)) / 1800 - self.sponge * (u - self.ub)
            dv += (self.vb - v.mean((1, 2), keepdim=True)) / 1800 - self.sponge * (v - self.vb)
            dw[1:-1] -= 0.5 * (self.sponge[1:] + self.sponge[:-1]) * w[1:-1]
            dt_h = self.scalar(th, km, u, v, w, self.hf * heat)
            dq = self.scalar(q, km, u, v, w, self.qf * heat)
            u, v, w = u0 + h * du, v0 + h * dv, w0 + h * dw
            w[0] = 0.0
            w[-1] = 0.0
            self.project(u, v, w, h)
            th, q = t0 + h * dt_h, q0 + h * dq
        self.u, self.v, self.w, self.th, self.q = u, v, w, th, q
        self.time += dt

    def stable_dt(self):
        m = torch.stack((self.u.abs().max() / self.dx + self.v.abs().max() / self.dx, self.w.abs().max() / self.dz)).sum().item()
        return min(8.0, 0.75 / max(m, 1e-3))

    def run(self, seconds, every=None, keep=None):
        """Advance. With `every`, store updraft fields and cloud masks at that interval."""
        end = self.time + seconds
        shots, clouds = [], []
        nxt = self.time
        while self.time < end - 1e-3:
            if every and self.time >= nxt - 1e-3:
                wc = 0.5 * (self.w[1:] + self.w[:-1])
                m = self.nz // 2
                shots.append((0.5 * (wc[0::2] + wc[1::2])[:keep or m] * 1000).clamp(-32000, 32000).short().cpu().numpy())
                clouds.append(self.cloud().cpu().numpy())
                nxt += every
            dt = min(self.stable_dt(), end - self.time, (nxt - self.time) if every else 1e9)
            self.step(max(dt, 0.05))
        return (np.stack(shots), np.stack(clouds)) if every else None

    def depth(self):
        """Mixed-layer top: the strongest stratification of the mean temperature."""
        m = self.th.mean((1, 2))
        return float(self.z[int((m[1:] - m[:-1]).argmax())] + 0.5 * self.dz)


def scale_velocity(heat, zi, t=300.0):
    return (G / t * heat / (1.15 * CP) * zi) ** (1 / 3)
