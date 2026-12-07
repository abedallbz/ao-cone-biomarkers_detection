"""Train the U-Net cone detector on simulated confocal AOSLO images.

    python scripts/01_train_detector.py            # ~10-15 min on a 2-core CPU
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conekit.detect import heatmap_target  # noqa: E402
from conekit.model import ConeUNet, standardize  # noqa: E402
from conekit.simulate import random_image  # noqa: E402


def make_set(n, size, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, size, size), np.float32)
    y = np.zeros_like(x)
    for i in range(n):
        img, gt, _ = random_image(rng, size)
        x[i], y[i] = standardize(img), heatmap_target(gt, img.shape)
    return x, y


def augment(xb, yb, rng):
    k = int(rng.integers(4))
    xb, yb = np.rot90(xb, k, axes=(1, 2)), np.rot90(yb, k, axes=(1, 2))
    if rng.uniform() < 0.5:
        xb, yb = xb[:, :, ::-1], yb[:, :, ::-1]
    xb = xb * rng.uniform(0.85, 1.15) + rng.normal(0, 0.05)
    return np.ascontiguousarray(xb), np.ascontiguousarray(yb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--crop", type=int, default=64)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "weights" / "cone_unet.pt"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    x_tr, y_tr = make_set(args.n_train, args.size, seed=1000 + args.seed)
    x_va, y_va = make_set(120, 128, seed=2000 + args.seed)
    print(f"simulated {len(x_tr)} training images in {time.time() - t0:.0f}s", flush=True)

    model = ConeUNet(base=16)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iters, pct_start=0.15)
    log = []
    t0 = time.time()
    for it in range(1, args.iters + 1):
        model.train()
        idx = rng.integers(0, len(x_tr), args.batch)
        oy, ox = rng.integers(0, args.size - args.crop + 1, 2)
        xb = x_tr[idx, oy : oy + args.crop, ox : ox + args.crop]
        yb = y_tr[idx, oy : oy + args.crop, ox : ox + args.crop]
        xb, yb = augment(xb, yb, rng)
        logits = model(torch.from_numpy(xb)[:, None])
        loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(yb)[:, None])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 100 == 0 or it == args.iters:
            model.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(
                    model(torch.from_numpy(x_va)[:, None]), torch.from_numpy(y_va)[:, None]
                ).item()
            log.append(dict(iter=it, train_loss=float(loss.item()), val_loss=vl, minutes=(time.time() - t0) / 60))
            print(f"iter {it:5d}  train {loss.item():.4f}  val {vl:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "train_log.json", "w") as f:
        json.dump(dict(config=vars(args), n_params=n_params, log=log), f, indent=1)
    print(f"saved {args.out} ({n_params / 1e6:.2f} M parameters)")


if __name__ == "__main__":
    main()
