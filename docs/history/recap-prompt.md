ok now lets execute your next steps of Run curriculum from easy and increase timesteps (e.g., --curriculum --curriculum-level easy --timesteps 5_000_000) to drive completion.
Strengthen task‑completion shaping (higher completion bonus, stronger progress scaling, or explicit penalties for loitering).
Generate a normalized video for qualitative inspection: normalizer.npz.

i would like you to tune the reward/curriculum or add waypoint‑aware features and rerun training so the glider correctly starts from start point then reaches each way point then after the last waypoint it goes into the end way point.