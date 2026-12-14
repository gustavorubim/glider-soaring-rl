"""Profile training-size minibatches and match initial actor and critic by supervised learning."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from altair_samples import DOC, OUT, ROOT, SEEDS, WIDTHS
from cockpit_train import digest, study
from day_world import parent
from stable_baselines3.common.policies import ActorCriticPolicy

BATCH = 1024
EPOCHS = 60


def network(width, seed, device):
    teacher = parent()
    torch.manual_seed(seed)
    return ActorCriticPolicy(
        teacher.observation_space,
        teacher.action_space,
        lambda _: 1e-5,
        net_arch=dict(pi=[width, width], vf=[width, width]),
    ).to(device)


def outputs(net, x):
    pi, vf = net.mlp_extractor(x)
    return net.action_net(pi), net.value_net(vf)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def measure(device, width):
    net = network(width, 450000001, device)
    x = torch.randn(BATCH, 704, device=device)
    act = torch.randn(BATCH, 2, device=device)
    old = torch.randn(BATCH, device=device)
    adv = torch.randn_like(old)
    target = torch.randn_like(old)

    def update():
        v, logp, _ = net.evaluate_actions(x, act)
        ratio = (logp - old).exp()
        loss = (
            0.5 * (v.flatten() - target).square().mean()
            - torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        )
        net.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        net.optimizer.step()
        return loss.item()

    for _ in range(6):
        update()
    sync(device)
    t = time.perf_counter()
    for _ in range(36):
        update()
    sync(device)
    return 1000 * (time.perf_counter() - t) / 36


def benchmark(device):
    data = dict(
        torch=torch.__version__,
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        batch=BATCH,
    )
    data["update_ms"] = {
        width: {dev: measure(dev, width) for dev in dict.fromkeys(["cpu", device])}
        for width in WIDTHS.values()
    }
    (DOC / "timing.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data, flush=True)


def initial(n, s):
    return OUT / f"initial-{n}-{s}.pt"


def train(n, s, x, y, z, mean, sd, log_std):
    net = network(WIDTHS[n], s, str(x.device))
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00005)
    rng = torch.Generator(device=x.device).manual_seed(s)
    t = time.perf_counter()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x), device=x.device, generator=rng).split(2048):
            pi, val = outputs(net, x[idx])
            loss = (pi - y[idx]).square().mean() + 0.25 * (val - z[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    with torch.no_grad():
        net.log_std.copy_(log_std)
        net.value_net.weight.mul_(sd)
        net.value_net.bias.mul_(sd).add_(mean)
        a, b = outputs(net, x)
        error = (a.clamp(-1, 1) - y.clamp(-1, 1)).square().mean().sqrt().item()
        value = ((b - mean) / sd - z).square().mean().sqrt().item()
    assert np.isfinite([value, error]).all()
    f = initial(n, s)
    torch.save(net.cpu().state_dict(), f)
    print(n, s, round(error, 4), round(value, 4), flush=True)
    return dict(
        name=n,
        seed=s,
        sha256=digest(f),
        action_rmse=error,
        normalized_value_rmse=value,
        elapsed=time.perf_counter() - t,
    )


def distill(device):
    study.B.one_thread()
    sources = [
        Path(__file__),
        DOC / "samples.json",
        DOC / "protocol.md",
        ROOT / "experiments/altair_samples.py",
    ]
    inputs = {f.relative_to(ROOT).as_posix(): digest(f) for f in sources}
    meta = DOC / "initial.json"
    if meta.exists():
        rows = json.loads(meta.read_text())
        assert rows["inputs"] == inputs
        assert all(digest(initial(r["name"], r["seed"])) == r["sha256"] for r in rows["runs"])
        return
    benchmark(device)
    data = json.loads((DOC / "samples.json").read_text())
    files = [OUT / f"sample-{i}.npy" for i in range(4)]
    assert all(digest(f) == r["sha256"] for f, r in zip(files, data["blocks"], strict=True))
    x = torch.from_numpy(np.concatenate([np.load(f) for f in files])).to(device)
    assert x.shape == (65536, 704)
    teacher = parent().policy.to(device)
    with torch.no_grad():
        y, v = outputs(teacher, x)
        mean, sd = v.mean(), v.std().clamp_min(1e-5)
        z = (v - mean) / sd
    runs = [train(n, s, x, y, z, mean, sd, teacher.log_std.detach()) for s in SEEDS for n in WIDTHS]
    meta.write_text(
        json.dumps(dict(inputs=inputs, runs=runs, device=device, epochs=EPOCHS), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    distill(parser.parse_args().device)
