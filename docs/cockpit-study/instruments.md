# Pilot information, from packets to a policy

## Boundaries

A one-second decision contains a declared navigation snapshot plus timestamped
packets. The same [receiver and calculators](../../experiments/cockpit.py) process
simulator observations and replay. Receivers reject future packets, nonfinite
values, unknown layouts and unsignalled clock jumps. They ignore duplicate or
older samples. A missing packet holds the previous value only within its time
limit. An explicit null invalidates the group. Zero is a real setting.
Each group adds a validity flag and clipped relative age. Clear the receiver,
turn history and policy stack between flights and on clock discontinuities.

The [simulator adapter](../../experiments/cockpit_train.py) uses the established
[PilotPanel](../../experiments/pilot_panel.py) for noisy indications. Aircraft
position, velocity, attitude and airspeed include independent noise. Wind
comes from the biased wind sensor. Gross and netto are the lagged simulated
readings. Declared task geometry and active waypoint are assumed available
each second. The altitude reference is a flat zero-elevation simulator
surface. The policy cannot read true thermals, future weather or realized
wind. The reference cloud image remains a synthetic pilot cue.

| Packet | Values in order | Expiry after | Study delivery |
|---|---|---:|---|
| gps | east, north (m), east and north velocity (m/s) | 2 s | 1 Hz |
| air | MSL height (m), TAS (m/s), true heading and bank (rad), yaw rate (rad/s) | 2 s | 1 Hz |
| vario | gross, netto (m/s) | 2 s | 1 Hz with a 5 s gap every 180 s |
| wind | velocity toward east and north (m/s) | 8 s | every 2 s with a 12 s gap every 360 s |
| setting | MC (m/s), auto flag, cleanliness fraction, ballast (L) | 15 s | every 5 s with a 25 s gap every 900 s |
| cloud | 49 synthetic cell intensities | 1 s | 1 Hz on the visual arm only |

The setting schedule draws from 0, 0.5, 1, 1.5, 2 and 3 m/s. At each
1,200-second boundary the simulator independently selects a value and
manual or automatic mode. Automatic mode may update every 30 s from past
complete-turn indications. This simplified model is not a reproduction of
a particular pilot's choices or XCSoar's automatic mode. Nominal configuration
is 500 kg, no water and clean wings. The study deliberately stresses packets
without assuming access to continuous IMU, terrain or aircraft-specific data.

The six primary cockpit variants have 107 channels per frame. The extensions
add 12. Every policy stacks eight frames. The observation-only adapter cannot
write commands. The [replay tool](../../experiments/cockpit_replay.py) converts
NumPy pixels to native numbers at the recorder. For a synthetic simulator
stream use `recorded(feed.fix).encode()` to serialize a sample. For an input
line use `Fix.decode(line)` and `InstrumentsV1("thermal").observe(fix)`,
keeping one calculator instance alive over the flight. The example
[packets](packets.jsonl) show a turn, packet loss and recovery. Starting
midstream loses prior filter history. The complete generated fixture has
[250 frames and vector hashes](simulation-replay.json).

## What the real desktop build exported

We ran [XCSoar 7.46.1](https://xcsoar.org/download/) in a separate Windows
simulator profile using the [synthetic IGC](synthetic.igc). The SHA-256 of
the portable archive was
`2fd7377045d2c5642c0c1e3b2498ce833d610181804eccae0079812bab506840`.
The [read-only Lua logger](../../experiments/cockpit_export.lua) samples
the [blackboard and settings](https://xcsoar.readthedocs.io/en/latest/lua.html)
once per second. A separate test timer in the isolated simulator started the
replay and varied manual MC at seconds 4, 12 and 28 (0, 2.5 and 1 m/s).
The logger itself never changes the device. The first desktop attempt stopped
at first-run setup. A relative-path attempt did not load the fixture because
XCSoar moved the IGC under logs. The successful run used the full path to the
moved file and the user-approved simulator-only profile.

| Exported field | Present / 87 |
|---|---:|
| Position, track, groundspeed, altitude and MC | 87 |
| Airspeed and bank | 32 |
| Total energy and netto vario | 0 |

The source was a synthetic position/altitude log. The airspeed and bank fields
that appeared later are derived or simulated. Do not treat them as calibrated
onboard measurements. The adapter withholds the air packet without verified
heading variation and a complete sensor set. Wind is absent. The setting mode
and 90 L nominal capacity come from fixture configuration. A separate declared
test leg supplies navigation. The converter uses the ordered callback sequence,
rejects UTC rewinds and skips duplicate measurement times. Logger timestamps
are receipt proxies. Sensor generation times and end-to-end lag still need
measurement. Don't use these incomplete vectors for flight guidance.

[Captured samples](xcsoar.csv) · [Golden replay checks](xcsoar-replay.json)

To reproduce the desktop check, use an isolated simulator profile only. Place
the logger in its Lua startup directory, load the synthetic IGC, vary MC,
and process the resulting log with `python experiments/cockpit_replay.py
--log PATH`. This import is deliberately limited to the test coordinates and
settings. Without the flag the script uses the saved fixture. For new flight
data supply the task, equipment metadata and local datum to the adapter.
Never commit identifiable flight logs.

## Performance calculation

Fit a quadratic through the nominal sink at 20, 27 and 34 m/s. Scale it
for the declared mass and clean-wing fraction. With along-course tailwind
u and crosswind v, groundspeed at TAS V is

```text
G(V) = sqrt(V² − v²) + u
V*   = argmin (sink(V) + MC) / G(V)
```

Search the aircraft's controllable 20–34 m/s range and reject an infeasible
ground track. MC zero minimizes still-air loss per distance along track.
Compute next and finish margins by summing distance × sink / groundspeed
along the remaining legs, using the estimated wind, finish radius, current
energy relative to a 24 m/s arrival and a 300 m research reserve. Also
calculate the MC-zero finish margin. This flatland model ignores obstacles
and unplanned lift. Negative margins are estimates of a deficit in no lift.

![Calculated speeds and altitude losses](polar.png)

### Independent check

We linked the [test harness](../../experiments/cockpit_reference.cpp) to
[XCSoar's stock GlidePolar](https://github.com/XCSoar/XCSoar/blob/d1576b969331124eea52eb74370d6f364cc7a0a8/src/Engine/GlideSolvers/GlidePolar.cpp)
at v7.46.1. We used the same three-point polynomial, 500 kg dry mass and
20–34 m/s command bounds. In 360 cases spanning eight settings, five winds,
three cleanliness levels and three water loads, maximum speed error was
below 1e−9 m/s. This verifies the shared polar calculation. It does not
validate the actual airframe, the XCSoar task solver or its complete
speed-to-fly modes. In 175 separate crosswind checks, 30 were untrackable.
The other speeds agreed with a 0.001 m/s grid search to within 0.002 m/s.

[Reference grid](polar.csv) · [Crosswind checks](crosswind.csv)

To regenerate the comparison binary from a Visual Studio 2022 x64 developer
shell, use the following commands from the project root.

```powershell
Set-Location experiments/results/cockpit-study
git clone --depth 1 --branch v7.46.1 https://github.com/XCSoar/XCSoar.git XCSoar
cl.exe /nologo /std:c++20 /DNDEBUG /FIcmath /D__builtin_isfinite=std::isfinite /EHsc /O2 /Gy /W0 /I XCSoar/src /I XCSoar/src/Engine ../../cockpit_reference.cpp XCSoar/src/Engine/GlideSolvers/GlidePolar.cpp XCSoar/src/Math/Angle.cpp XCSoar/src/Math/ZeroFinder.cpp /link /OPT:REF
Set-Location ../../..
.\.venv\Scripts\python.exe experiments/cockpit_polar.py --binary experiments/results/cockpit-study/cockpit_reference.exe
```

The archived grid also supports offline validation without XCSoar installed.
