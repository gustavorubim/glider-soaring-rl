"""Cockpit-only observations for the scripted replay pilot."""

from types import SimpleNamespace


def cockpit_action(pilot, env):
    state = env.state
    signals = SimpleNamespace(
        state=SimpleNamespace(
            x=state.x, y=state.y, heading=state.heading, alt=env.pilot_altitude, vz=env.pilot_climb
        ),
        task=env.task,
        sensed_lift=env.sensed_lift,
    )
    return pilot.act(signals)[None]
