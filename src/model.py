"""Short-window experiments. Definitions used by fitting, inference and the local API."""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from project import CFG, MODELS, PLAN, digest

torch.set_num_threads(1)
TR = CFG["train"]


class Locator(nn.Module):
    def __init__(self, d):
        super().__init__()
        width, z = CFG["encoder"]
        self.enc = nn.Sequential(
            nn.Linear(2 * d, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(TR["dropout"]),
            nn.Linear(width, z),
            nn.GELU(),
        )
        self.reg = nn.Sequential(
            nn.Linear(z, CFG["regressor"]), nn.GELU(), nn.Linear(CFG["regressor"], 2)
        )
        self.dec = nn.Sequential(nn.Linear(z, 64), nn.GELU(), nn.Linear(64, 2 * d))

    def forward(self, x):
        z = self.enc(x)
        return self.reg(z), z


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def encode(x):
    m = np.isfinite(x)
    v = np.clip((np.where(m, x, -110) + 110) / 80, 0, 1)
    return np.concatenate((v, m.astype("float32")), axis=-1).astype("float32")


def matched(full, short, gen):
    """Preserve each prefix's AP count and signed deviations but decouple them from AP identities."""
    a = np.full_like(full, np.nan)
    for i, (f, s) in enumerate(zip(full, short)):
        q = np.flatnonzero(np.isfinite(s))
        pick = gen.choice(np.flatnonzero(np.isfinite(f)), size=len(q), replace=False)
        a[i, pick] = f[pick] + (s[q] - f[q])
    return a


def substitute(x, seed):
    g = np.random.default_rng(seed)
    a = np.stack([matched(x[:, 4], x[:, j], g) for j in range(4)], axis=1)
    assert np.array_equal(np.isfinite(a).sum(2), np.isfinite(x[:, :4]).sum(2))
    d0 = np.sort(x[:, :4] - x[:, 4:5], axis=-1)
    d1 = np.sort(a - x[:, 4:5], axis=-1)
    assert np.allclose(d0, d1, atol=1e-4, equal_nan=True)
    return a


def decode_loss(est, target, d):
    m = target[:, d:]
    rec = (((est[:, :d].sigmoid() - target[:, :d]) ** 2) * m).sum(1) / m.sum(1).clamp_min(1)
    seen = F.binary_cross_entropy_with_logits(est[:, d:], m, reduction="none").mean(1)
    return rec.mean() + TR["mask_bce"] * seen.mean()


def pairloss(net, short, full, y, arm):
    # Batch order: short view, full fingerprint. Same supervised sample budget in all arms.
    uv, z = net(torch.cat((short, full)))
    pos = F.smooth_l1_loss(uv, torch.cat((y, y)), beta=0.5)
    aux = zero = pos.new_zeros(())
    if arm not in ("Plain", "Perm", "Real"):
        aux = decode_loss(net.dec(z[: len(y)]), full, full.shape[-1] // 2)
    agreement = F.mse_loss(uv[: len(y)], uv[len(y) :]) if arm in ("Pair", "Shift") else zero
    loss = pos + TR["reconstruction"] * aux + TR["align"] * agreement
    return loss, pos, aux, agreement


def fit(data, train, valid, site, arm, seed, split, epochs, output=None):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    true = data["y"]
    src = data["x"]
    cols = np.flatnonzero(np.isfinite(src[train, 4]).any(0))
    x = src[train][:, :, cols].copy()
    d = len(cols)
    mu = true[train].mean(0)
    scale = np.maximum(true[train].std(0), 1)
    clean = tensor(encode(x[:, 4]))
    y = tensor((true[train] - mu) / scale)
    if arm.startswith("Perm"):
        # 4 paired randomizations, sampled cyclically. No validation/test row is used.
        views = [tensor(encode(substitute(x, seed + 2711 * q))) for q in range(4)]
    else:
        views = [tensor(encode(x[:, :4]))]
    if len(valid):
        vv = tensor(encode(src[valid, :4][:, :, cols])).reshape(-1, 2 * d)
        vt = tensor((true[valid] - mu) / scale).repeat_interleave(4, 0)
    net = Locator(d)
    opt = torch.optim.AdamW(net.parameters(), lr=TR["lr"], weight_decay=TR["weight_decay"])
    history = []
    oof = {}
    gen = np.random.default_rng(seed + 710)
    g2 = np.random.default_rng(seed + 17)
    for ep in range(1, epochs + 1):
        order = gen.permutation(len(train))
        steps = gen.integers(0, 4, size=len(train))
        obs = views[(ep - 1) % len(views)][np.arange(len(train)), steps, :]
        if arm == "Plain":
            obs = clean
        if arm == "Shift":
            off = tensor(g2.uniform(-TR["bias"], TR["bias"], (len(train), 1)) / 80)
            obs = torch.cat([(obs[:, :d] + off * obs[:, d:]).clamp(0, 1), obs[:, d:]], 1)
        net.train()
        total = np.zeros(4)
        for k in range(0, len(order), TR["batch"]):
            ix = order[k : k + TR["batch"]]
            opt.zero_grad(set_to_none=True)
            losses = pairloss(net, obs[ix], clean[ix], y[ix], arm)
            losses[0].backward()
            nn.utils.clip_grad_norm_(net.parameters(), TR["clip_norm"])
            opt.step()
            total += np.array([v.item() for v in losses]) * len(ix)
        row = dict(
            site=site,
            split=split,
            arm=arm,
            seed=seed,
            epoch=ep,
            n_train=len(train),
            n_valid=len(valid),
            d=d,
        )
        row.update(
            dict(zip(["objective", "coord_loss", "decoder", "agreement"], total / len(train)))
        )
        if len(valid):
            net.eval()
            with torch.no_grad():
                flat = net(vv)[0]
                row["val_loss"] = float(F.smooth_l1_loss(flat, vt, beta=0.5))
                row["train_eval_loss"] = float(F.smooth_l1_loss(net(obs)[0], y, beta=0.5))
                pred = flat.numpy().reshape(-1, 4, 2) * scale + mu
                err = np.linalg.norm(pred - true[valid, None], axis=-1)
                row["val_mean"] = err.mean()
                for j in range(4):
                    row["val_m" + str(j + 1)] = err[:, j].mean()
                if ep >= TR["epoch_min"] and ep % TR["step"] == 0:
                    oof[ep] = pred
        history.append(row)
    assert np.isfinite(total).all()
    meta = dict(
        site=site,
        arm=arm,
        seed=seed,
        split=split,
        epochs=epochs,
        rows=len(train),
        d=int(d),
        seconds=time.perf_counter() - t0,
        total_parameters=sum(t.numel() for t in net.parameters()),
        forward_parameters=sum(t.numel() for p in [net.enc, net.reg] for t in p.parameters()),
    )
    if output is not None:
        pack = dict(
            weights=net.state_dict(),
            site=site,
            arm=arm,
            seed=seed,
            epochs=epochs,
            features=data["features"].tolist(),
            cols=cols.tolist(),
            mu=mu.tolist(),
            scale=scale.tolist(),
            config=digest(PLAN),
            model_version=CFG["version"],
        )
        torch.save(pack, output)
        meta.update(file=output.name, sha256=digest(output))
    return history, oof, meta


class Predictor:
    def __init__(self, path):
        p = torch.load(path, map_location="cpu", weights_only=True)
        if p["config"] != digest(PLAN):
            raise ValueError("Weight/experiment configuration mismatch")
        self.columns = np.array(p["cols"])
        self.keys = p["features"]
        self.center = np.array(p["mu"])
        self.scale = np.array(p["scale"])
        self.net = Locator(len(self.columns))
        self.net.load_state_dict(p["weights"])
        self.net.eval()

    @torch.inference_mode()
    def __call__(self, x, latent=False):
        q = x[:, self.columns]
        a = tensor(encode(q))
        y, z = self.net(a)
        ret = y.numpy() * self.scale + self.center
        blank = ~np.isfinite(q).any(1)
        ret[blank] = self.center
        return (ret, z.numpy()) if latent else ret


def members(site, arm, seeds=None):
    if seeds is None:
        seeds = CFG["ensemble_seed"]
    return [Predictor(MODELS / f"{site}_{arm}_{seed}.pt") for seed in seeds]


def forward(models, x):
    flat = x.reshape(-1, x.shape[-1])
    out = []
    for m in models:
        out.append(
            np.concatenate([m(flat[j : j + 1024]) for j in range(0, len(flat), 1024)]).reshape(
                x.shape[:-1] + (2,)
            )
        )
    return np.stack(out)
