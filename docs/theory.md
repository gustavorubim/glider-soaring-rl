# Equations and principles

This page states the models the simulator and the learning pipeline use, with the equations as
they are coded, and the reasoning behind each choice. Code paths are given so every equation can
be checked against its implementation.

Conventions: $x$ east, $y$ north, altitude $h$ above ground, heading $\psi$ measured from north
towards east, bank $\phi$ positive right wing down, time step $\Delta t = 1$ s.

## 1. Glider dynamics (ASK-21, 3-DoF point mass)

`soaring_rl/envs/glider_dynamics.py`

| Quantity | Value |
|---|---|
| Mass $m$ | 500 kg |
| Wing area $S$ | 17.95 m² |
| Drag polar $C_D = C_{D0} + k C_L^2$ | $C_{D0} = 0.0108$, $k = 0.0185$, $C_{L,max} = 1.5$ |
| Speeds | stall 18 m/s, best glide 24 m/s, never exceed 55 m/s |
| Limits | bank ±60°, roll rate 30°/s |

**Controls.** The policy outputs $a = (a_\phi, a_v) \in [-1, 1]^2$.
Bank target $\phi^* = 60° \cdot a_\phi$, reached at most 30°/s. Speed target
$V^* = V_{L/D} + 10\,a_v$ m/s, clipped to $[V_s + 2, V_{NE} - 10]$; airspeed moves toward it at
$0.5 (V^* - V)$ m/s², at most 2 m/s².

**Coordinated turn.**

$$\dot\psi = \frac{g \tan\phi}{V}, \qquad R_{turn} = \frac{V^2}{g \tan\phi}$$

The coordinated-flight controller limits the achieved bank so its load factor fits
the available lift at the updated airspeed. Its maximum sustainable load is
$q S C_{L,max}/(mg)$. When this falls to one or below the controller levels the wings.
The polar and turn rate both use the achieved bank. This approximates an envelope-protected
controller. Stall and spin transients are outside the point-mass model.

At 25 m/s and 45° bank, $R_{turn} \approx 64$ m, which is why 150 m thermals can still be climbed.

**Sink from the polar.** Load factor $n = 1/\cos\phi$. With dynamic pressure $q = \tfrac12 \rho V^2$,

$$C_L = \frac{n\,m g}{q S}, \qquad C_D = C_{D0} + k C_L^2, \qquad w_{sink} = n\,\frac{V}{C_L / C_D}$$

Best glide ratio is about 34. Below stall the sink is $5 + 2 (V_s - V)$ m/s.

**Motion.** Air-relative velocity plus wind $(w_x, w_y, w_z)$ and thermal lift $w_{th}$:

$$v_x = V \sin\psi + w_x, \quad v_y = V \cos\psi + w_y, \quad v_z = w_{th} + w_z - w_{sink}$$

Here $V$ is horizontal speed through the air. The egocentric observation uses the same
speed, while the legacy observation retains its GPS groundspeed feature. At reset, 25 m/s
through the air is added to the local mean wind to obtain the initial ground velocity.
Positions advance with the trapezoid rule.

## 2. Wind

`soaring_rl/envs/wind_model.py`

Mean wind follows a logarithmic (Prandtl) profile with height, from a per-task speed and
direction. The task's wind speed is the 10 m reference; at 1000 m the profile gives about twice
that (3 m/s at 10 m is 6 m/s at 1000 m). Turbulence is a first-order Dryden-like process: length scale $L = \min(h, 1000)$ m,
time constant $\tau = L / V$, intensity $\sigma = 0.1\,\bar U$, fading above 100 m as
$e^{-(h - 100)/1000}$.

## 3. Thermals

`soaring_rl/envs/thermal_model.py`

**Placement.** Positions are uniform over the task area plus a 10 km margin, with
$N = \lfloor \text{density} \times \text{area} \rfloor$ thermals.

**Size and strength.** Radius $r \sim \text{LogNormal}(\ln r_{med}, 0.4)$, clipped to
$[0.6\,r_{med}, 2.8\,r_{med}]$. Core strength $w_0 \sim \text{LogNormal}(\ln 1.2, 0.4)$ m/s,
clipped to $[0.2, 2.4]$.

**Radial profile** at distance $d$ from the centre:

$$f(d) = \begin{cases} 1 & d < 0.3r \\ \exp\!\left(-2\left(\frac{d - 0.3r}{0.7r}\right)^2\right) & 0.3r \le d < r \\ -0.2\left(1 - \frac{d - r}{r}\right) & r \le d < 2r \\ 0 & d \ge 2r \end{cases}$$

The ring of weak sink outside the core stands for the air that sinks around a thermal.

**Vertical profile** (after Lenschow and Stephens), with $z^* = h / h_{top}$:
$g = 0.6 + z^*$ for $z^* < 0.4$, else $(1 - z^*)/0.6$; zero above the top. The field's lift is
$w_{th} = \sum_i w_{0,i}\, f_i(d_i)\, g_i(h)$.

### How realistic is the sky?

The default sky was fitted to WeGlide circling data: median radius 450 m and 0.25 to 0.7
thermals per km². Allen (2006, NASA/TM-2006-214382) models updrafts in the convective boundary
layer of depth $z_i$:

$$D = 0.203 \left(\frac{z}{z_i}\right)^{1/3} \left(1 - 0.25\,\frac{z}{z_i}\right) z_i, \qquad N_{area} = \frac{1.2}{z_i D}$$

For $z_i \approx 2$ to 2.5 km at mid height, $D \approx 280$ to 350 m (radius about 150 m) and
$N \approx 1.5$ to 2.5 per km². The number of thermals met per km of straight flight,
$\lambda \approx \text{density} \times 2r$, is similar in both skies (about 0.5 per km), but the WeGlide
sky covers about three times more ground with lift. The **realistic sky** uses Allen's numbers:
median radius 150 m, 1.5 to 2.5 per km². This is a deep, summer boundary layer; for $z_i$ of 1 to
1.5 km Allen gives narrower (radius about 65 to 110 m) and more numerous updrafts. The sources and a
comparison with measured thermal sizes are in [thermal_realism.md](thermal_realism.md).

**Drift.** In the realistic sky the thermal field, and its clouds, move with the air mass the
glider is in: each step the field shifts by the mean wind at the glider's height. A glider
circling in a thermal then drifts with it, as in a real thermal that leans with the wind. The field wraps
round its bounds so it never runs out upwind. Without drift, a glider in wind is carried out of
any thermal it circles in, which made strong wind look harder than it is.

## 4. What the pilot knows

`soaring_rl/envs/wrappers.py`, `soaring_rl/envs/clouds.py`

The agent never sees the thermal list. Its per-step observation is egocentric:

| Feature | Scaling |
|---|---|
| Relative bearing to the next turnpoint | $\sin, \cos$ |
| Distance to the turnpoint, distance left on the task | /10 km, / task length |
| Height above the 150 m floor, climb rate $v_z$ | /1000 m, /3 m/s |
| Lift reading | /3 m/s |
| Airspeed, bank, turn rate | $V/30 - 1$, $\phi/60°$, $\dot\psi/0.3$ |
| Time left, task started | fraction, 0/1 |
| Estimated wind along and across the course (heading-relative in older profiles) | /10 m/s |
| Cloud map (optional) | 7 × 7 grid, below |

The completion pilot stacks eight consecutive observations. The clearance-trained pilot uses four frames and a short memory of lift encountered along its own track.

**Sensors in the realistic sky.**

- *Vario.* The lift reading is a lagged, noisy netto vario:
  $\hat w_t = \hat w_{t-1} + \frac{\Delta t}{\tau + \Delta t}(w_{th} - \hat w_{t-1})$ with $\tau = 2$ s,
  plus noise of 0.15 m/s.
- *Wind estimate.* The known wind is the mean wind plus an error that wanders slowly:
  $e_t = a\,e_{t-1} + \sqrt{1 - a^2}\,\sigma\,\varepsilon_t$, $a = e^{-\Delta t/300\text{ s}}$, $\sigma = 1$ m/s per axis.
- *Clouds.* Each thermal has a cloud with probability 0.7, placed with a 400 m error per axis,
  with a strength guess $w_0 \cdot \text{LogNormal}(0, 0.5)$. Dead clouds with no thermal under
  them add 30% more cues. The map grid is 7 × 7 cells of 1.5 km in the glider's frame, from 2 km
  behind to 8 km ahead and 5 km either side. Each cell holds
  $\tanh\!\left(\max_j s_j\, e^{-\|c - p_j\|^2 / (2 \cdot 600^2)} / 2\right)$: the best-looking
  cloud near that cell. A max is used instead of a sum so that a sky full of cumulus does not
  saturate the map.

## 5. Reward

`SoaringEnv._compute_energy_reward`

The reward is shaped with a potential, the glide-range surplus in km:

$$\Phi = \frac{L \cdot \max(h - h_{min}, 0) - d_{togo}}{1000}, \qquad r_t = 10\,(\Phi_t - \Phi_{t-1}) - 0.01 + b_t$$

The eight-frame policy uses wind-adjusted remaining distance and caps this potential at zero. It sets $L = 34$, the nominal best glide ratio. Gaining height in lift and closing on the goal both
raise $\Phi$; gliding at best L/D in still air leaves it unchanged; circling in sink lowers it.
Sparse terms $b_t$: +10 per turnpoint, +300 for finishing, −100 for hitting the floor. The time
cost of 0.01 per second rewards speed.

Why $L$ matters: with $L = 20$, below the true 34, plain gliding raised $\Phi$, so the agent
learned to glide and the crash penalty, thousands of steps away, was discounted to almost nothing.
Setting $L$ to the polar's value removed that loophole and was the key fix of phase 2.

The shaping is $\Phi_t - \Phi_{t-1}$ rather than $\gamma \Phi_t - \Phi_{t-1}$ (Ng, Harada and
Russell, 1999). With $\gamma = 0.995$ the difference is small, but it is not exactly policy
invariant.

The capped policy uses the difference form with a ceiling of zero on glide surplus.
With `--pbrs`, the implementation instead applies the PPO discount to the next
potential and sets that potential to zero on a finish, landout or scored deadline.
All three outcomes end the finite task and SB3 stops the value estimate there.

## 6. Learning

`experiments/run.py`, `experiments/pretrain_demos.py`

1. **Demonstrations.** A scripted pilot circles at a fixed bank when its lift reading passes a
   threshold and cruises to the turnpoint otherwise. 200 demo flights are recorded.
2. **Supervised warm start.** The actor is fitted to the pilot's actions (MSE); the critic is
   fitted to discounted demo returns.
3. **PPO** (Schulman et al., 2017), MLP policy and value nets 256-256, $\gamma = 0.995$,
   GAE $\lambda = 0.95$, clip 0.2, entropy 0.005, learning rate $3 \times 10^{-4}$, 4 envs × 2048 steps,
   batch 256, 10 epochs.
4. **Staged tasks.** Small triangles, then large ones, then random tasks (1 to 3 turnpoints,
   30 to 200 km, random density and wind), then the realistic sky. Each stage starts from the
   previous checkpoint. When a stage adds observation features, the new input weights start at
   zero, so the policy first acts exactly as before (`widen_obs`).
5. **Selection and test.** Checkpoints are chosen on validation seeds; every number reported is on
   held-out test seeds that neither training nor selection used.

## 7. Thermal detection in real flights

`data.py`

Fixes are classified with a 45 s sliding window: a window is circling when its accumulated turn is
at least 360°, mean turn rate at least 3°/s and direction consistency at least 0.75. Adjacent
windows merge into segments of at least 90 s. Each segment's centre and radius come from Pratt's
algebraic circle fit, which minimises $\sum_i (x_i^2 + y_i^2 + D x_i + E y_i + F)^2$ subject to
$D^2 + E^2 - 4F = 1$.

## References

- M. J. Allen, *Updraft Model for Development of Autonomous Soaring Uninhabited Air Vehicles*,
  AIAA 2006-1510 / NASA/TM-2006-214382. https://ntrs.nasa.gov/citations/20050041655
- D. H. Lenschow and P. L. Stephens, *The role of thermals in the convective boundary layer*,
  Boundary-Layer Meteorology 19, 1980.
- A. Y. Ng, D. Harada and S. Russell, *Policy invariance under reward transformations*, ICML 1999.
- J. Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347, 2017.
- V. Pratt, *Direct least-squares fitting of algebraic surfaces*, SIGGRAPH 1987.
