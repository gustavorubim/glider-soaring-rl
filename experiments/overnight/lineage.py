"""Trace the selected PPO archive back through the commands and source revisions that built it."""

import argparse
import importlib.metadata
import json
import platform
import shlex
import subprocess
import sys
import time
import zipfile
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXP), str(EXP.parent)]
from overnight.exact_replication import source_for  # noqa: E402
from overnight.lab import digest, save  # noqa: E402
from overnight.report import command_argument  # noqa: E402


def revision(directory):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip()


def describe(root, selection):
    events = [
        json.loads(line)
        for line in (root / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    starts = {e["job"]: e for e in events if e["status"] == "started" and e.get("command")}
    makers = {}
    for e in starts.values():
        cmd = e["command"]
        if "--out" in cmd and not any(Path(x).name in ("run.py", "bench.py") for x in cmd):
            dst = Path(cmd[cmd.index("--out") + 1])
            makers[(Path(e["cwd"]) / dst).resolve()] = e
    found = {}
    checkouts = {}
    stages = []
    visiting = set()

    def portable(path):
        rel = path.resolve().relative_to(root)
        return "$RUN/" + str(rel)

    def checkout(path):
        tag = path.resolve().relative_to(root / "snapshots").parts[0]
        base = root / "snapshots" / tag
        if tag not in checkouts:
            checkouts[tag] = revision(base)
        return base

    def track(path):
        path = Path(path).resolve()
        if path in found:
            return found[path]
        if path in visiting:
            raise ValueError("cycle in artifact ancestry")
        visiting.add(path)
        if not path.is_file():
            raise ValueError(f"missing training artifact {path}")
        info = dict(path=portable(path), sha256=digest(path), parents=[])
        if path.suffix == ".zip" and zipfile.is_zipfile(path):
            import hashlib

            with zipfile.ZipFile(path) as z:
                if "policy.pth" in z.namelist():
                    info["policy_sha256"] = hashlib.sha256(z.read("policy.pth")).hexdigest()
        command = None
        cwd = None
        if path.is_relative_to(root / "snapshots"):
            base = checkout(path)
            rel = str(path.relative_to(base))
            blob = subprocess.check_output(
                ["git", "rev-parse", "HEAD:" + rel], cwd=base, text=True
            ).strip()
            on_disk = subprocess.check_output(
                ["git", "hash-object", str(path)], cwd=base, text=True
            ).strip()
            if blob != on_disk:
                raise ValueError("tracked ancestor differs from its Git blob")
            info.update(kind="committed artifact", source=checkouts[base.name], repo_path=rel)
        elif path.is_relative_to(root / "trials"):
            folder = path.parent.parent if path.parent.name == "ckpt" else path.parent
            cfg = json.loads((folder / "config.json").read_text())
            job = f"{cfg['name']}-{cfg['seed']}"
            event = starts.get(job)
            if event:
                cwd = Path(event["cwd"])
                command = event["command"]
            else:
                cwd = source_for(root, cfg)
                log = root / "logs" / (job + ".log")
                if log.exists():
                    first = log.open().readline().strip()
                    command = json.loads(first) if first.startswith("[") else shlex.split(first)
            if not revision(cwd).startswith(cfg["commit"]):
                raise ValueError("training command and saved source differ")
            info.update(
                kind="PPO",
                training_seed=cfg["seed"],
                source=revision(cwd),
                config_sha256=digest(folder / "config.json"),
            )
            dependencies = [cfg.get("init_model"), cfg.get("replay_bank")]
            if cfg.get("bc_reg", 0):
                dependencies.append(cfg.get("bc_demos"))
            for value in dependencies:
                if value:
                    info["parents"].append(track(cwd / Path(value)))
        elif path.parent in makers:
            event = makers[path.parent]
            command = event["command"]
            cwd = Path(event["cwd"])
            info.update(kind="auxiliary training", source=revision(cwd))
            for i, arg in enumerate(command[:-1]):
                if arg in (
                    "--model",
                    "--expert-model",
                    "--source",
                    "--fast",
                    "--safe",
                    "--data",
                    "--recipient",
                    "--donor",
                    "--validation-data",
                ):
                    info["parents"].append(track(cwd / Path(command[i + 1])))
        elif path.suffix == ".json" and path.stat().st_size < 2000000:
            # A literal replay seed bank is sufficient to reconstruct the input. Retain its hash.
            info.update(kind="recorded JSON input", input_utf8=path.read_bytes().decode("utf-8"))
        else:
            info.update(
                kind="external training artifact",
                reproduction="requires the recorded input with this checksum",
            )
        if cwd is not None:
            if cwd.is_relative_to(root / "snapshots"):
                checkout(cwd)
            info["working_directory"] = portable(cwd)
        if command:
            for arg in command:
                p = Path(arg)
                if p.is_absolute() and p.is_relative_to(root / "snapshots"):
                    checkout(p)
            info["command"] = " ".join(command_argument(v, root) for v in command)
        elif info["kind"] == "PPO":
            info["reproduction"] = "no original training command found"
        found[path] = info["sha256"]
        visiting.remove(path)
        stages.append(info)
        return found[path]

    leaf = track(selection["model"])
    if leaf != selection["sha256"]:
        raise ValueError("selected checkpoint hash differs")
    software = {
        n: importlib.metadata.version(n)
        for n in (
            "numpy",
            "torch",
            "gymnasium",
            "stable-baselines3",
            "sb3-contrib",
            "numba",
            "scipy",
        )
    }
    return dict(
        candidate=selection["name"],
        sha256=leaf,
        stages=stages,
        checkouts=checkouts,
        runtime=dict(
            python=platform.python_version(),
            os=platform.system(),
            machine=platform.machine(),
            packages=software,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--development-policy", help="inspect an archived development policy")
    a = parser.parse_args()
    root = a.root.resolve()
    out = a.out.resolve()
    if a.development_policy:
        selected = json.loads((root / "state.json").read_text())["registry"][a.development_policy]
    else:
        while not (root / "locked.json").exists():
            if not a.wait:
                raise ValueError("final selection pending")
            if (root / "STOP").exists():
                return
            time.sleep(20)
        selected = json.loads((root / "locked.json").read_text())["candidate"]
    result = describe(root, selected)
    out.mkdir(parents=True, exist_ok=True)
    for stage in result["stages"]:
        if "input_utf8" in stage:
            target = out / "training-inputs" / (stage["sha256"] + ".json")
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(stage.pop("input_utf8").encode("utf-8"))
            if digest(target) != stage["sha256"]:
                raise ValueError("bundled auxiliary input changed")
            stage["bundled_input"] = str(target.relative_to(out))
    save(out / "training-lineage.json", result)
    lines = [
        "# Reproducing the selected policy",
        "",
        f"Checkpoint `{result['candidate']}`, SHA-256 `{result['sha256']}`. The stages below are in dependency order. The archive hash identifies the shipped file. The policy-state hashes identify its learned parameters.",
        "",
        "Set `RUN` to a new output directory and run these commands from a clone containing the experiment commits. Use Python and package versions recorded in [the lineage record](training-lineage.json). Keep each command's environment count and random seed. Library builds can affect numerical results.",
        "",
        "\x60\x60\x60bash",
        'mkdir -p "$RUN/snapshots"',
    ]
    for name, commit in result["checkouts"].items():
        lines.append(f'git worktree add --detach "$RUN/snapshots/{name}" {commit}')
    lines += ["\x60\x60\x60", ""]
    for row in result["stages"]:
        lines.extend(
            [
                f"### {row['kind']} · {Path(row['path']).name}",
                "",
                f"Expected artifact `{row['path']}`. SHA-256 `{row['sha256']}`.",
            ]
        )
        if row.get("command"):
            wd = row["working_directory"].replace("$RUN", '"${RUN}"', 1)
            lines.extend(
                [
                    "",
                    "\x60\x60\x60bash",
                    "(cd " + wd + " && " + row["command"] + ")",
                    "\x60\x60\x60",
                ]
            )
        elif row["kind"] == "recorded JSON input":
            target = root / row["path"].removeprefix("$RUN/")
            lines.extend(
                [
                    "",
                    "```bash",
                    "mkdir -p " + command_argument(str(target.parent), root),
                    "cp "
                    + shlex.quote("docs/overnight-data/" + row["bundled_input"])
                    + " "
                    + command_argument(str(target), root),
                    "```",
                ]
            )
        elif row.get("reproduction"):
            lines += ["", row["reproduction"].capitalize() + "."]
        lines.append("")
    (out / "reproduce-selected.md").write_text("\n".join(lines).rstrip() + "\n")
    if not a.development_policy:
        save(
            root / "lineage.ready.json",
            dict(
                candidate=selected["name"],
                unresolved=[v["path"] for v in result["stages"] if "reproduction" in v],
            ),
        )


if __name__ == "__main__":
    main()
