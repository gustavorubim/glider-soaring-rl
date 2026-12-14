"""Retrospective probe of lift acquisition versus sustained turning flight."""

import numpy as np
import pandas as pd
import torch
from cockpit import NAMES, WIDTH
from cockpit_train import frozen, study
from predict_data import OUT, REPORT
from predict_train import JOBS, SEEDS, check, dataset


def masks(x):
    frames = x.reshape(-1, 8, WIDTH)

    def signal(name):
        return frames[:, :, NAMES.index(name)]

    valid = (
        (signal("air_valid") > 0.5) & (signal("vario_valid") > 0.5) & (signal("started") > 0.5)
    ).all(1)
    flat = (signal("bank").abs() < 1 / 6).all(1)
    quiet = (signal("netto") <= 0.35 / 3).all(1)
    turning = (signal("bank").abs() >= 1 / 3).all(1)
    return {"quiet": valid & flat & quiet, "turning": valid & turning}


def rows(arm, s, p, y, flight, regimes):
    for group, mask in regimes.items():
        usable = mask & torch.isfinite(y)
        for k in [0, *torch.unique(flight).tolist()]:
            pick = usable & (flight == k) if k else usable
            if not pick.any():
                continue
            diff = p[pick] - y[pick]
            yield dict(
                arm=arm,
                train_seed=s,
                regime=group,
                seed=k,
                n=int(pick.sum()),
                observed=float(y[pick].mean()),
                forecast=float(p[pick].mean()),
                brier=float(diff.square().mean()),
            )


def paired(df):
    # Resample whole courses, retaining their paired frame counts. Use the same
    # sampled seed indices for both arms. These are diagnostic intervals.
    rng = np.random.default_rng(204110000)
    for group, g in df[df.seed != 0].groupby("regime"):
        keys = sorted(g.seed.unique())
        n = g.drop_duplicates("seed").set_index("seed").loc[keys].n.to_numpy()
        weight = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=6000) * n
        seeds = rng.multinomial(3, [1 / 3] * 3, size=6000)

        def matrix(arm):
            return (
                g[g.arm == arm]
                .pivot(index="seed", columns="train_seed", values="brier")
                .loc[keys, list(SEEDS)]
                .to_numpy()
            )

        for exp, ctrl in [("predict", "practice"), ("combined", "solver")]:
            d = matrix(exp) - matrix(ctrl)
            delta = ((weight @ d) * seeds).sum(1) / (weight.sum(1) * 3)
            lo, hi = np.percentile(delta, [2.5, 97.5])
            yield dict(
                regime=group,
                arm=exp,
                control=ctrl,
                flights=len(keys),
                delta=np.average(d.mean(1), weights=n),
                lo=lo,
                hi=hi,
            )


@torch.inference_mode()
def main():
    study.B.one_thread()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tx, _, ty, _ = dataset("teach")
    prior = ty[:, 0].nanmean()
    teach = masks(tx)
    base = {k: ty[v, 0].nanmean() for k, v in teach.items()}
    del tx, ty
    x, _, y, f = dataset("probe")
    group = masks(x)
    data = list(rows("constant", 0, prior.expand_as(y[:, 0]), y[:, 0], f, group))
    for k, v in group.items():
        data.extend(rows("regime_prior", 0, base[k].expand_as(y[:, 0]), y[:, 0], f, {k: v}))
    for arm, s in JOBS:
        check(arm, s)
        path = OUT / f"{arm}-{s}"
        model, _ = frozen(path)
        actor = model.policy.mlp_extractor.policy_net.to(device)
        head = torch.nn.Linear(256, 4)
        head.load_state_dict(torch.load(path / "head.pt", map_location="cpu", weights_only=True))
        head.to(device)
        p = torch.cat([head(actor(b.to(device)))[:, 0].sigmoid().cpu() for b in x.split(2048)])
        data.extend(rows(arm, s, p, y[:, 0], f, group))
    df = pd.DataFrame(data)
    df.to_csv(REPORT / "acquisition.csv", index=False)
    pairs = pd.DataFrame(paired(df))
    pairs.to_csv(REPORT / "acquisition-pairs.csv", index=False)
    print(
        df[df.seed == 0]
        .groupby(["regime", "arm"])[["n", "observed", "forecast", "brier"]]
        .mean()
        .round(5)
        .to_string()
    )
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
