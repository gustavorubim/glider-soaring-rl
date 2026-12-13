"""Procedural scenario families for the overnight generalization study."""

from dataclasses import dataclass, replace

from .task_generator import BOSS, CURRICULUM_HARD, TaskDistribution


@dataclass(frozen=True)
class NightTasks:
    families: tuple[TaskDistribution, ...]
    mirror: bool = True
    recovery_fraction: float = 0.0

    def __call__(self, rng):
        distribution = self.families[int(rng.integers(len(self.families)))]
        cfg = distribution(rng)
        if self.mirror and rng.random() < 0.5:
            cfg["turnpoints"] = [(-x, y) for x, y in cfg["turnpoints"]]
        if self.recovery_fraction:
            cfg["recovery_launch"] = rng.random() < self.recovery_fraction
        return cfg


ORDINARY = replace(BOSS, total_km=(45.0, 140.0), thermal_radius=(130.0, 230.0))
SPARSE = replace(
    ORDINARY, total_km=(40.0, 115.0), thermal_density=(0.65, 1.3), wind_speed=(0.0, 2.5)
)
WIND = replace(ORDINARY, wind_speed=(2.5, 4.5), thermal_density=(1.6, 2.6))
LONG = replace(ORDINARY, total_km=(130.0, 200.0), thermal_density=(1.7, 2.6), wind_speed=(0.0, 2.5))
COMBINED = replace(
    ORDINARY,
    total_km=(55.0, 145.0),
    thermal_density=(0.9, 1.7),
    thermal_radius=(100.0, 190.0),
    wind_speed=(1.5, 3.5),
)
EASY = replace(
    ORDINARY, total_km=(30.0, 80.0), thermal_radius=(200.0, 350.0), wind_speed=(0.0, 2.0)
)
MANY = replace(ORDINARY, n_turnpoints=(3, 4, 5), min_leg_frac=0.07)
NIGHT_LEVELS = {
    name: NightTasks((family,))
    for name, family in {
        "ordinary": ORDINARY,
        "sparse": SPARSE,
        "wind": WIND,
        "long": LONG,
        "combined": COMBINED,
        "easy": EASY,
        "many": MANY,
    }.items()
}
NIGHT_LEVELS.update(
    recovery=NightTasks((ORDINARY, SPARSE, WIND, EASY, COMBINED), recovery_fraction=0.40),
    departure=NightTasks((ORDINARY, SPARSE, WIND, EASY, LONG), recovery_fraction=0.18),
    still=NightTasks(
        (replace(BOSS, total_km=(100.0, 140.0), thermal_density=(0.0, 0.0), wind_speed=(0.0, 0.0)),)
    ),
    balanced=NightTasks((CURRICULUM_HARD, ORDINARY, SPARSE, WIND, LONG, EASY, MANY)),
    difficult=NightTasks((ORDINARY, SPARSE, SPARSE, WIND, WIND, COMBINED, EASY)),
    broad=NightTasks((BOSS, ORDINARY, CURRICULUM_HARD, COMBINED, MANY, LONG)),
)
