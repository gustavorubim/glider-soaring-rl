# How directly does the glider fly?

The frozen general PPO completed 220/360 core courses versus 104/360 for the
scripted thermal pilot. On the shifted set they each completed 92/210. The script
kept 300 m clearance throughout 89 of those finishes, versus 82 for PPO. With
deliberate climbing turns disabled, the scripted pilot finished 24/360 core
courses and 9/210 shifted courses. All comparisons use the same physical
launches, instrument readings, flight scorer and whole-route final-glide rule.

| On courses both pilots finished | Core (93 courses) | Shifted (68 courses) |
|---|---:|---:|
| Straight and on course, scripted → PPO | 47.8% → 25.0% | 54.2% → 29.7% |
| In sustained circles, scripted → PPO | 51.6% → 19.8% | 43.2% → 22.1% |
| Mean PPO difference in circling time | −41.6 min | −21.0 min |
| Mean PPO difference in elapsed time | −5.7 min | −4.2 min |
| Mean PPO difference in distance flown | +4.4 km | +2.4 km |

Straight and on course requires bank under 15° and ground track within 15° of
the bearing to the next waypoint. A circle requires at least 270° of continuous
same-direction turning at bank of 15° or more. Partial turns and off-course glides
can fall outside both categories. Percentages are whole-flight shares averaged
over common finishes. The comparison with recorded competition flights uses a
GPS-derived detector and a separately filtered cohort. [Paired results](scripted-benchmark.json) ·
[Raw scripted flights](scripted-controls.csv) · [Field comparison](locked-flight-behaviour.md)

## One 60 km course

Seed 4906017 was the shared shifted finish nearest the median difference in
straight-on-course share. The script spent 26.9 minutes circling, flew 86.7 km
and finished in 60.9 minutes. PPO circled for only 8.7 minutes, flew 110.7 km and
finished in 77.2 minutes. Both stayed above 667 m. The replay checks the original
fingerprint, outcome, duration, turnpoints, reserve exposure, circling and straight
flight against the recorded episode before rendering. [Flight GIF](../media/overnight_general/scripted-shifted.gif) ·
[Case selection and telemetry](straight-course.json)
