"""Run a bounded, resumable overnight search; freeze once before the independent test."""

import argparse
import fcntl
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.lab import (  # noqa: E402
    batch_score,
    event,
    gate,
    measure,
    ordering,
    paired,
    save,
    score,
    train,
)
from overnight.panels import cases  # noqa: E402
from overnight.replicate import replicate  # noqa: E402

# Each intervention uses the same environment-action interface and receives genuine terminal outcomes.
RECIPES = {
    "memory": ("balanced", "mixed", ["--pilot-memory", "--lr", ".000010"]),
    "recovery": ("recovery", "mixed", ["--pilot-memory", "--lr", ".000012"]),
    "route_training": (
        "broad",
        "mixed",
        [
            "--speed-guidance",
            "route",
            "--gamma",
            ".999",
            "--finish-bonus",
            "600",
            "--lr",
            ".000010",
        ],
    ),
    "changing": ("balanced", "changing", ["--pilot-memory", "--lr", ".000008"]),
    "sparse_wind": (
        "difficult",
        "mixed",
        ["--pilot-memory", "--lr", ".000012", "--ent-coef", ".001"],
    ),
    "reserve": (
        "departure",
        "mixed",
        ["--reserve-cost", ".08", "--race-clock", "100", "--lr", ".000008"],
    ),
    "long_credit": (
        "broad",
        "mixed",
        [
            "--gamma",
            ".9995",
            "--pbrs",
            "--finish-bonus",
            "600",
            "--pilot-memory",
            "--lr",
            ".000008",
        ],
    ),
    "mild_updates": (
        "balanced",
        "mixed",
        ["--lr", ".000005", "--n-epochs", "5", "--target-kl", ".008"],
    ),
    "slow_discount": (
        "departure",
        "changing",
        ["--gamma", ".9985", "--lr", ".000008", "--finish-bonus", "500", "--pilot-memory"],
    ),
    "wind_recovery": (
        "difficult",
        "changing",
        ["--speed-guidance", "route", "--pilot-memory", "--gamma", ".998", "--lr", ".000010"],
    ),
    "short_credit": ("recovery", "mixed", ["--gamma", ".990", "--pilot-memory", "--lr", ".000008"]),
    "low_entropy": (
        "broad",
        "mixed",
        ["--lr", ".000006", "--n-epochs", "5", "--speed-guidance", "route", "--pilot-memory"],
    ),
}


def utc(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc).timestamp()


def registered(root):
    return json.loads((root / "initial_candidates.json").read_text())


def add_scores(state, part, data, refs):
    for name, rows in data.items():
        state.setdefault(part, {})[name] = dict(
            **measure(rows),
            vs_cap=paired(refs["cap"], rows),
            vs_warm=paired(refs["warm"], rows),
            gates=[gate(refs[x], rows) for x in ("cap", "warm")],
        )


def shortlist(data, registry, refs, limit):
    eligible = [n for n in data if n not in ("cap", "warm")]
    eligible.sort(key=lambda n: (gate(refs["cap"], data[n]), ordering(data[n])), reverse=True)
    # Reserve room for independent initializations and search mechanisms.
    picked = []
    family_count = {}
    for n in eligible:
        family = n.split(".s")[0]
        if family_count.get(family, 0) >= 2:
            continue
        picked.append(registry[n])
        family_count[family] = family_count.get(family, 0) + 1
        if len(picked) >= limit:
            break
    return picked


def diversity_gate(ref, rows):
    if not gate(ref, rows):
        return False
    for changing in ("0", "1"):
        a = [r for r in ref if r["changing"] == changing]
        b = [r for r in rows if r["changing"] == changing]
        if a and (
            measure(b)["finished"] < measure(a)["finished"]
            or measure(b)["landouts"] > measure(a)["landouts"] + 1
        ):
            return False
    return True


def choose_parent(state, registry, generation):
    ranks = state.get("rank", {})
    refs = [x for x in ("cap", "warm") if x in ranks]
    if not refs:
        return registry["cap"]
    anchor = max(
        refs, key=lambda n: (ranks[n]["finished"], ranks[n]["safe"], -ranks[n]["landouts"])
    )
    good = [n for n in ranks if n in registry and all(ranks[n]["gates"])]
    if good and generation % 3:
        return registry[
            max(good, key=lambda n: (ranks[n]["finished"], ranks[n]["safe"], -ranks[n]["landouts"]))
        ]
    return registry[anchor if generation % 3 else "cap"]


def recipes_for_round(root, state, generation):
    recipes = dict(RECIPES)
    additions = root / "additional_recipes.json"
    if additions.exists():
        recipes.update(json.loads(additions.read_text()))
    history = state.get("family_history", {})
    # Exploration terms prevent a single early lucky seed from consuming the night.
    t = sum(len(v) for v in history.values()) + 1

    def ucb(name):
        points = history.get(name, [])
        if not points:
            return float("inf")
        return sum(points) / len(points) + 2.0 * math.sqrt(math.log(t + 1) / len(points))

    names = sorted(recipes, key=lambda n: (-ucb(n), list(recipes).index(n)))
    return [(n, recipes[n]) for n in names[:3]]


def rank(root, engine, state, registry, selected, jobs):
    candidates = [registry["cap"], registry["warm"], *selected]
    data = batch_score(root, engine, candidates, "rank", jobs)
    if not all(n in data for n in ("cap", "warm")):
        raise RuntimeError("reference ranking failed")
    add_scores(state, "rank", data, data)
    return data


def final_panel(root, engine, chosen, panel, jobs):
    items = cases(panel)
    conditions = list(dict.fromkeys(label for label, _, _, _ in items))
    work = []
    for label in conditions:
        n = sum(item[0] == label for item in items)
        for offset in range(0, n, 5):
            for cand in chosen:
                work.append((cand, label, offset, min(5, n - offset)))
    # Start long courses early so short flights can fill the remaining cores.
    work.sort(
        key=lambda j: (
            not any(x in j[1] for x in ("long", "km_300", "km_200")),
            j[2],
            j[1],
            j[0]["name"],
        )
    )

    def task(job):
        c, label, off, n = job
        return c["name"], score(root, engine, c, panel, condition=label, offset=off, count=n)

    data = {c["name"]: [] for c in chosen}
    with ThreadPoolExecutor(jobs) as pool:
        for n, rows in pool.map(task, work):
            data[n].extend(rows)
    for n, rows in data.items():
        if len(rows) != len(items) or len({(r["condition"], r["seed"]) for r in rows}) != len(
            items
        ):
            raise ValueError(f"incomplete sealed panel {panel} for {n}")
    return data


def publish_lock(root, locked):
    """Publish the checkpointed nomination and its event, including after a restart."""
    path = root / "locked.json"
    if path.exists():
        if json.loads(path.read_text()) != locked:
            raise ValueError("persisted nomination conflicts with the checkpoint")
    else:
        save(path, locked)
    log = root / "events.jsonl"
    if log.exists():
        with log.open() as f:
            for line in f:
                record = json.loads(line)
                if record.get("status") == "candidate_locked":
                    if (
                        record.get("candidate") != locked["candidate"]
                        or record.get("eligible") != locked["eligible"]
                        or record.get("locked_utc") != locked["utc"]
                    ):
                        raise ValueError("nomination event conflicts with the checkpoint")
                    return
    event(
        root,
        "candidate_locked",
        candidate=locked["candidate"],
        eligible=locked["eligible"],
        locked_utc=locked["utc"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--search-until", required=True)
    p.add_argument("--until", required=True)
    p.add_argument("--jobs", type=int, default=7)
    a = p.parse_args()
    root = a.root.resolve()
    engine = a.engine.resolve()
    trainer = a.trainer.resolve()
    lock = (root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = utc(a.until)
    search_stop = utc(a.search_until)
    status = root / "state.json"
    state = (
        json.loads(status.read_text())
        if status.exists()
        else dict(generation=0, rank={}, family_history={})
    )
    existing_lock = root / "locked.json"
    if existing_lock.is_file() and state.get("locked") != json.loads(existing_lock.read_text()):
        raise ValueError("cannot resume search across an existing nomination")
    event(root, "supervisor_start", pid=os.getpid(), search_until=a.search_until, until=a.until)
    while not (root / "initial_candidates.json").exists():
        save(
            root / "heartbeat.json",
            dict(pid=os.getpid(), phase="initial screening", time=time.time()),
        )
        if time.time() >= search_stop:
            raise RuntimeError("initial screen has not completed")
        time.sleep(15)
    registry = {c["name"]: c for c in registered(root)}
    if "registry" in state:
        registry.update(state["registry"])

    def checkpoint(phase):
        state.update(phase=phase, registry=registry, pid=os.getpid())
        save(status, state)

    live = threading.Event()

    def heartbeat():
        while not live.is_set():
            save(
                root / "heartbeat.json",
                dict(
                    pid=os.getpid(),
                    phase=state.get("phase", "bootstrap"),
                    generation=state["generation"],
                    time=time.time(),
                ),
            )
            live.wait(30)

    threading.Thread(target=heartbeat, daemon=True).start()
    if not state.get("initialized"):
        checkpoint("initial ranking")
        extras = root / "explore_candidates.json"
        if extras.exists():
            registry.update({c["name"]: c for c in json.loads(extras.read_text())})
        data = batch_score(root, engine, registry.values(), "screen", a.jobs)
        if not all(n in data for n in ("cap", "warm")):
            raise RuntimeError("reference screening failed")
        add_scores(state, "initial_screen", data, data)
        rank(root, engine, state, registry, shortlist(data, registry, data, 8), a.jobs)
        state["initialized"] = True
        checkpoint("ready")
    while time.time() < search_stop and "locked" not in state:
        generation = state["generation"] + 1
        planpath = root / "plans" / f"{generation:03}.json"
        if planpath.exists():
            plan = json.loads(planpath.read_text())
        else:
            parent = choose_parent(state, registry, generation)
            plan = []
            for name, (level, profile, opts) in recipes_for_round(root, state, generation):
                for s in (0, 1):
                    seed = 1000 + generation * 10 + s
                    options = list(opts)
                    if (
                        json.loads(Path(parent["config"]).read_text()).get("pilot_memory")
                        and "--pilot-memory" not in options
                    ):
                        options.append("--pilot-memory")
                    plan.append(
                        dict(
                            name=f"g{generation:02}_{name}",
                            family=name,
                            seed=seed,
                            parent=parent,
                            level=level,
                            profile=profile,
                            options=options,
                            steps=500000,
                        )
                    )
            save(planpath, plan)
        checkpoint(f"train wave {generation}")

        def fit(j):
            try:
                return train(
                    root,
                    trainer,
                    j["name"],
                    j["seed"],
                    j["parent"],
                    j["level"],
                    j["profile"],
                    j["options"],
                    j["steps"],
                )
            except Exception as error:
                event(root, "training_error", job=j["name"], seed=j["seed"], message=str(error))
                return []

        with ThreadPoolExecutor(min(a.jobs, 6)) as pool:
            trained = [c for group in pool.map(fit, plan) for c in group]
        if not trained:
            raise RuntimeError("all training jobs failed")
        registry.update({c["name"]: c for c in trained})
        extras = root / "explore_candidates.json"
        added = []
        if extras.exists():
            for c in json.loads(extras.read_text()):
                if c["name"] not in registry:
                    registry[c["name"]] = c
                    added.append(c)
        checkpoint(f"screen wave {generation}")
        group = [registry["cap"], registry["warm"], plan[0]["parent"], *trained, *added]
        data = batch_score(
            root, engine, group, "screen", a.jobs, shift=10000000 + generation * 10000
        )
        if not all(n in data for n in ("cap", "warm")):
            raise RuntimeError("reference screening failed")
        report = {}
        add_scores(report, "scores", data, data)
        save(root / "waves" / f"{generation:03}.json", report)
        for name in dict.fromkeys(j["family"] for j in plan):
            # Each training seed contributes once. Validation selection is explicit.
            gains = []
            for j in [j for j in plan if j["family"] == name]:
                rs = [
                    v
                    for n, v in report["scores"].items()
                    if n.startswith(j["name"] + ".s" + str(j["seed"]) + ".")
                ]
                if rs:
                    best = max(rs, key=lambda v: (v["finished"], v["safe"], -v["landouts"]))
                    anchor = report["scores"][j["parent"]["name"]]
                    gains.append(
                        best["finished"]
                        - anchor["finished"]
                        - 0.25 * max(0, best["landouts"] - anchor["landouts"])
                    )
            if gains:
                state["family_history"].setdefault(name, []).append(sum(gains) / len(gains))
        checkpoint(f"rank wave {generation}")
        rank(root, engine, state, registry, shortlist(data, registry, data, 4), a.jobs)
        state["generation"] = generation
        checkpoint("wave complete")
        event(
            root,
            "wave_complete",
            generation=generation,
            training_jobs=len(plan),
            ranked=len(state["rank"]),
        )
    if "locked" not in state:
        checkpoint("independent confirmation")
        names = sorted(
            (n for n in state["rank"] if n not in ("cap", "warm")),
            key=lambda n: (
                all(state["rank"][n]["gates"]),
                state["rank"][n]["finished"],
                state["rank"][n]["safe"],
            ),
            reverse=True,
        )
        top = []
        seen = set()
        for n in names:
            family = n.split(".s")[0]
            if family in seen:
                continue
            top.append(registry[n])
            seen.add(family)
            if len(top) == 4:
                break
        if not top:
            raise RuntimeError("no auditable experimental candidate")
        data = batch_score(
            root, engine, [registry["cap"], registry["warm"], *top], "confirm", a.jobs
        )
        add_scores(state, "confirmation", data, data)
        valid = [
            c
            for c in top
            if c["name"] in data
            and all(diversity_gate(data[x], data[c["name"]]) for x in ("cap", "warm"))
        ]
        available = [c for c in top if c["name"] in data]
        selected = max(valid or available, key=lambda c: ordering(data[c["name"]]))
        # Before opening any sealed test, repeat the same physical flights with
        # zero rewards delivered to the caller. A mismatch invalidates the candidate.
        neutral_args = ("screen", 17000000, False, "night:ordinary@changing", 0, 4)
        clean = score(root, engine, selected, *neutral_args)
        hidden = score(
            root, engine, selected, "screen", 17000000, True, "night:ordinary@changing", 0, 4
        )
        if clean != hidden:
            raise ValueError("reward intervention changed closed-loop flight")
        state["locked"] = dict(
            candidate=selected, eligible=bool(valid), utc=datetime.now(timezone.utc).isoformat()
        )
        checkpoint("locked before test")
    publish_lock(root, state["locked"])
    chosen = [registry["cap"], registry["warm"], state["locked"]["candidate"]]
    replicate_pool = ThreadPoolExecutor(1)
    replicas = replicate_pool.submit(replicate, root, engine, chosen[-1])
    for panel in ("general", "core", "stress"):
        if panel in state.get("final", {}):
            continue
        checkpoint("sealed " + panel)
        data = final_panel(root, engine, chosen, panel, a.jobs)
        state.setdefault("final", {})
        summary = {}
        add_scores(summary, "scores", data, data)
        state["final"][panel] = summary["scores"]
        checkpoint(panel + " finished")
    try:
        state["replications"] = replicas.result()
    finally:
        replicate_pool.shutdown()
    raw = {}
    for c in chosen:
        raw[c["name"]] = score(root, engine, c, "screen", 18000000, mode="off")
    add_scores(state, "standalone_policy", raw, raw)
    checkpoint("post-lock challenge")
    # Reward intervention and additional fresh sensitivity blocks; the tested checkpoint stays locked.
    idx = state.get("challenge_blocks", 0)
    while time.time() < stop or idx == 0:
        cond = "night:ordinary@changing"
        shift = 20000000 + idx * 10000
        jobs = [(c, neutral) for c in chosen for neutral in (False, True)]

        def check(j):
            c, neutral = j
            return c["name"], neutral, score(root, engine, c, "screen", shift, neutral, cond, 0, 4)

        with ThreadPoolExecutor(a.jobs) as pool:
            pack = {(n, b): rs for n, b, rs in pool.map(check, jobs)}
        for c in chosen:
            if pack[c["name"], False] != pack[c["name"], True]:
                raise ValueError("policy outcome changed when reward hidden")
        # Each additional block gives fresh physical performance evidence independent of the selection pools.
        block = batch_score(root, engine, chosen, "screen", a.jobs, shift=shift)
        summ = {}
        add_scores(summ, "scores", block, block)
        save(root / "challenges" / f"{idx:03}.json", summ)
        idx += 1
        state["challenge_blocks"] = idx
        checkpoint("post-lock challenge")
    live.set()
    checkpoint("overnight computation finished")
    event(root, "overnight_compute_complete", generation=state["generation"], challenge_blocks=idx)


if __name__ == "__main__":
    main()
