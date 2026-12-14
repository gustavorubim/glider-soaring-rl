"""Measure what each trained policy learned on independent, fixed histories."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from cockpit import NAMES, WIDTH, InstrumentsV1
from cockpit_stress import override
from cockpit_train import digest, frozen, make_vec, study
from predict_data import OUT, REPORT, launches, parent
from predict_train import JOBS, check, dataset, teacher_targets


@torch.inference_mode()
def paired(case):
    sky, _, level, seed, _ = case
    archive = OUT / "sensitivity" / f"{seed}.npz"
    vec = make_vec("visual", level, sky)
    feed = vec.venv.venv.envs[0].env.pipeline
    boxes = {mode: InstrumentsV1("visual") for mode in ("zero", "high")}
    frames = {mode: np.zeros((8, WIDTH), np.float32) for mode in boxes}
    samples = []
    try:
        vec.seed(seed)
        x = vec.reset()
        while True:
            fix = feed.fix
            for mode, box in boxes.items():
                f = frames[mode]
                f[:-1] = f[1:].copy()
                f[-1] = box.observe(override(fix, mode))
            if fix.tick % 5 == 0:
                samples.append(np.stack([x[0], *(v.ravel() for v in frames.values())]))
            old = x.reshape(1, 8, WIDTH)[:, :, :88].copy()
            old[:, :, 63:] = 0
            u = parent().predict(old.reshape(1, -1), deterministic=True)[0]
            x, _, done, _ = vec.step(u)
            if done[0]:
                break
    finally:
        vec.close()
    np.savez(archive, x=np.array(samples))


def histories(workers):
    folder = OUT / "sensitivity"
    folder.mkdir(exist_ok=True)
    cases = launches("probe")
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        list(pool.map(paired, cases))
    x, u, _, seed = dataset("probe")
    matrices = []
    for _, _, _, k, _ in cases:
        with np.load(folder / f"{k}.npz") as data:
            sub = data["x"]
            np.testing.assert_array_equal(sub[:, 0], x[seed == k].numpy())
            matrices.append(sub[:, 1:])
    z = torch.from_numpy(np.concatenate(matrices))
    mask = teacher_targets(z[:, 0], u)[1] & teacher_targets(z[:, 1], u)[1]
    assert torch.equal(mask, teacher_targets(x, u)[1])
    last = z[mask, :, -WIDTH:]
    assert (last[:, 0, NAMES.index("mc")] == 0).all() and (last[:, 1, NAMES.index("mc")] == 1).all()
    path = folder / "matched.npz"
    np.savez(path, x=z[mask].numpy(), seed=seed[mask].numpy())
    path.with_suffix(".json").write_text(
        json.dumps(dict(sha256=digest(path), probe=digest(OUT / "probe.npz")))
    )
    print("verified probe rows", len(x), "eligible", int(mask.sum()))


def scores(y, p):
    valid = torch.isfinite(y[:, 0])
    d = (p[valid] - y[valid]).abs()
    return dict(
        lift_brier=float(d[:, 0].square().mean()),
        best_mae=float(d[:, 1].mean()),
        energy_mae=float(d[:, 2].mean()),
        reserve_brier=float((p[:, 3] - y[:, 3]).square().mean()),
    )


@torch.inference_mode()
def evaluate():
    study.B.one_thread()
    path = OUT / "sensitivity" / "matched.npz"
    assert json.loads(path.with_suffix(".json").read_text()) == dict(
        sha256=digest(path), probe=digest(OUT / "probe.npz")
    )
    with np.load(path) as archive:
        z = torch.from_numpy(archive["x"])
        seeds = archive["seed"]
    x, _, y, flight = dataset("probe")
    _, _, teaching, _ = dataset("teach")
    target = 10 * z[:, :, -WIDTH + NAMES.index("stf")]
    delta = target[:, 1] - target[:, 0]
    # Independent of CUDA rollout math. Use the GPU only for batched diagnostic inference.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Diagnostic device", device)
    forecast = []
    response = []
    for arm, s in [("constant", 0), *JOBS]:
        if arm == "constant":
            p = torch.nanmean(teaching, dim=0).expand_as(y)
        else:
            check(arm, s)
            folder = OUT / f"{arm}-{s}"
            model, _ = frozen(folder)
            policy = model.policy.to(device)
            head = torch.nn.Linear(256, 4)
            head.load_state_dict(
                torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
            )
            head.to(device)
            actor = policy.mlp_extractor.policy_net
            p = torch.cat([head(actor(t.to(device))).cpu() for t in x.split(2048)])
            p[:, [0, 3]] = p[:, [0, 3]].sigmoid()
            a = (
                torch.cat(
                    [
                        policy.action_net(actor(t.to(device))).cpu()
                        for t in z.flatten(0, 1).split(2048)
                    ]
                )
                .reshape(-1, 2, 2)
                .clamp(-1, 1)
            )
            speed = (24 + 10 * a[:, :, 1]).clamp_min(20)
            diff = speed[:, 1] - speed[:, 0]
            for key in [0, *np.unique(seeds)]:
                m = (seeds == key) if key else np.ones(len(seeds), bool)
                response.append(
                    dict(
                        arm=arm,
                        train_seed=s,
                        seed=key,
                        n=int(m.sum()),
                        target=float(delta[m].mean()),
                        change=float(diff[m].mean()),
                        absolute=float(diff[m].abs().mean()),
                        faster=float((diff[m] > 0).float().mean()),
                        bank=float((a[m, 1, 0] - a[m, 0, 0]).abs().mean()),
                    )
                )
        for key in [0, *torch.unique(flight).tolist()]:
            ix = flight == key if key else torch.ones_like(flight, dtype=torch.bool)
            forecast.append(
                dict(
                    arm=arm,
                    train_seed=s,
                    seed=key,
                    n=int(ix.sum()),
                    complete=int(torch.isfinite(y[ix, 0]).sum()),
                    **scores(y[ix], p[ix]),
                )
            )
    for label, rows in [("predictions", forecast), ("sensitivity", response)]:
        df = pd.DataFrame(rows)
        df.to_csv(REPORT / (label + ".csv"), index=False)
        print(df[df.seed == 0].groupby("arm").mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--histories", action="store_true")
    parser.add_argument("--workers", type=int, default=7)
    a = parser.parse_args()
    if a.histories:
        histories(a.workers)
    else:
        evaluate()
