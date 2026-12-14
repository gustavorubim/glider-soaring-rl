"""Exploratory check for MC response outside the supervised flight regime."""

import numpy as np
import pandas as pd
import torch
from cockpit import NAMES, WIDTH
from cockpit_train import frozen, study
from predict_data import OUT, REPORT, launches
from predict_train import JOBS, check, dataset


def regimes(x):
    def get(k):
        return x[:, -WIDTH + NAMES.index(k)]

    valid = (
        (get("started") > 0.5)
        & (get("setting_valid") > 0.5)
        & (get("air_valid") > 0.5)
        & (get("ground") > 0)
    )
    cruising = get("bank").abs() < 1 / 6
    high = get("height") >= 0.45
    return dict(
        cruise=valid & cruising & high,
        low=valid & cruising & ~high,
        turning=valid & (get("bank").abs() >= 1 / 3),
        unavailable=get("setting_valid") == 0,
    )


@torch.inference_mode()
def main():
    study.B.one_thread()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, _, _, seed = dataset("probe")
    groups = []
    for _, _, _, k, _ in launches("probe"):
        with np.load(OUT / "sensitivity" / f"{k}.npz") as raw:
            np.testing.assert_array_equal(raw["x"][:, 0], x[seed == k].numpy())
            groups.append(raw["x"][:, 1:])
    z = torch.from_numpy(np.concatenate(groups))
    cases = regimes(z[:, 0])
    matched = (
        pd.read_csv(REPORT / "sensitivity.csv").query("seed==0").set_index(["arm", "train_seed"])
    )
    cases["expired_history"] = cases["unavailable"] & (z[:, 0] == z[:, 1]).all(1)
    rows = []
    for arm, s in JOBS:
        check(arm, s)
        model, _ = frozen(OUT / f"{arm}-{s}")
        p = model.policy.to(device)
        actions = (
            torch.cat(
                [
                    p.action_net(p.mlp_extractor.policy_net(b.to(device))).cpu()
                    for b in z.flatten(0, 1).split(2048)
                ]
            )
            .reshape(-1, 2, 2)
            .clamp(-1, 1)
        )
        speed = (24 + 10 * actions[:, :, 1]).clamp_min(20)
        d = speed[:, 1] - speed[:, 0]
        np.testing.assert_allclose(
            float(d[cases["cruise"]].mean()), matched.loc[(arm, s), "change"], atol=1e-5
        )
        for label, ix in cases.items():
            rows.append(
                dict(
                    arm=arm,
                    train_seed=s,
                    regime=label,
                    n=int(ix.sum()),
                    change=float(d[ix].mean()),
                    absolute=float(d[ix].abs().mean()),
                    bank=float((actions[ix, 1, 0] - actions[ix, 0, 0]).abs().mean()),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "context.csv", index=False)
    print(
        df.groupby(["arm", "regime"])[["n", "change", "absolute", "bank"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
