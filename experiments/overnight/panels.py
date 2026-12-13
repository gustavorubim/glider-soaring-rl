"""Validation panels and a separately locked independently seeded qualification split."""

from soaring_rl.envs.task_generator import CORE_BUCKETS, REAL_BUCKETS, STRESS_BUCKETS

# Families, clock, weather generator and seed disjointness are fixed for the campaign.
SCREEN = [
    ("test:boss", "reference"),
    ("night:sparse", "changing"),
    ("night:wind", "changing"),
    ("night:ordinary", "changing"),
    ("test:wind_2", "reference"),
    ("night:long", "changing"),
]
RANK = SCREEN + [
    ("night:many", "changing"),
    ("night:combined", "changing"),
    ("test:dens_1", "reference"),
    ("test:width_250m", "reference"),
]
CONFIRM = RANK + [("night:ordinary", "shifted"), ("night:wind", "shifted")]
GENERAL = [
    ("night:" + x, "shifted")
    for x in ("ordinary", "sparse", "wind", "long", "many", "combined", "easy")
]
PANELS = {
    "screen": (SCREEN, 4, 3100000),
    "rank": (RANK, 8, 3300000),
    "confirm": (CONFIRM, 12, 3700000),
    "general": (GENERAL, 30, 4900000),
    "null": ([("night:still", "changing")], 12, 5900000),
}


def cases(panel):
    if panel in ("soundings", "sonde_dev"):
        from soaring_rl.envs.observed_wind import catalogue

        test = panel == "soundings"
        n = len(catalogue()[1]["transfer" if test else "development"])
        profiles = ("sonde_test", "sonde_log_test") if test else ("sonde_dev", "sonde_log_dev")
        names = ("ordinary", "sparse", "long")
        return [
            (
                f"night:{names[i % 3]}@{prof}",
                f"night:{names[i % 3]}",
                prof,
                (7500000 if test else 7400000) + i,
            )
            for i in range(n)
            for prof in profiles
        ]
    if panel == "polar":
        return [
            (f"night:{name}@{profile}", f"night:{name}", profile, 6500000 + 1000 * k + i)
            for k, name in enumerate(("ordinary", "wind", "long"))
            for profile in ("shifted", "polar")
            for i in range(10)
        ]
    if panel == "streets":
        return [
            (f"night:{name}@{profile}", f"night:{name}", profile, 5500000 + 1000 * k + i)
            for k, name in enumerate(("ordinary", "sparse", "wind", "many"))
            for profile in ("shifted", "streets")
            for i in range(15)
        ]
    if panel in ("core", "stress"):
        names = CORE_BUCKETS if panel == "core" else STRESS_BUCKETS
        return [
            (name, "test:" + name, "reference", 39000 + 1000 * list(REAL_BUCKETS).index(name) + i)
            for name in names
            for i in range(30)
        ]
    families, n, base = PANELS[panel]
    return [
        (f"{level}@{sky}", level, sky, base + 1000 * k + i)
        for k, (level, sky) in enumerate(families)
        for i in range(n)
    ]
