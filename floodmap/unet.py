"""U-Net pixel classifier on VV, VH (a strong learned baseline).

Inputs per pixel: VV and VH (dB, standardised with the training events' mean
and spread) and a valid-pixel flag; invalid pixels are zeroed. The loss is
binary cross-entropy over valid pixels with the two classes weighted to equal
total weight, so - like the gradient-boosting classifier - the output
probability corresponds to a 50/50 class prior and plugs into the same MRF and
contour-tree models. Training length is fixed in advance (no early stopping on
any held-out event): ITERS steps of random 256 x 256 crops with flips and
rotations, AdamW, cosine learning-rate decay, mixed precision.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ITERS = 3000
BATCH = 16
CROP = 256
LR = 1e-3
DB_CLIP = (-50.0, 5.0)


class _Block(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, cin=3, base=32, depth=4):
        super().__init__()
        ch = [base * 2 ** k for k in range(depth + 1)]
        self.down = nn.ModuleList([_Block(cin, ch[0])] + [_Block(ch[k], ch[k + 1]) for k in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[k + 1], ch[k], 2, stride=2) for k in reversed(range(depth))])
        self.dec = nn.ModuleList([_Block(2 * ch[k], ch[k]) for k in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for k, block in enumerate(self.down):
            x = block(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)[:, 0]


def _stack(data, events):
    vv = np.concatenate([data[e]["vv"] for e in events])
    vh = np.concatenate([data[e]["vh"] for e in events])
    valid = np.concatenate([data[e]["valid"] for e in events])
    label = np.concatenate([data[e]["label"] for e in events]) == 1
    return vv, vh, valid, label


def _inputs(vv, vh, valid, norm):
    (m_vv, s_vv), (m_vh, s_vh) = norm
    x = np.stack([(np.clip(vv, *DB_CLIP) - m_vv) / s_vv, (np.clip(vh, *DB_CLIP) - m_vh) / s_vh,
                  valid.astype(np.float32)], axis=1)
    x[:, :2][~np.broadcast_to(valid[:, None], x[:, :2].shape)] = 0.0
    return np.nan_to_num(x, nan=0.0).astype(np.float32)


def train(data, events, seed, device="cuda", log=None):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    vv, vh, valid, label = _stack(data, events)
    keep = valid.reshape(len(valid), -1).any(1)
    vv, vh, valid, label = vv[keep], vh[keep], valid[keep], label[keep]
    norm = [(float(np.clip(a[valid], *DB_CLIP).mean()), float(np.clip(a[valid], *DB_CLIP).std()))
            for a in (vv, vh)]
    pi = float(label[valid].mean())
    X = torch.from_numpy(_inputs(vv, vh, valid, norm)).to(device)
    Y = torch.from_numpy(label.astype(np.float32)).to(device)
    W = torch.from_numpy(np.where(valid, np.where(label, 0.5 / pi, 0.5 / (1 - pi)), 0.0)
                         .astype(np.float32)).to(device)
    n, _, h, w = X.shape
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=ITERS, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    model.train()
    for it in range(ITERS):
        idx = torch.randint(0, n, (BATCH,), device=device, generator=gen)
        r0 = torch.randint(0, h - CROP + 1, (BATCH,), device=device, generator=gen)
        c0 = torch.randint(0, w - CROP + 1, (BATCH,), device=device, generator=gen)
        rows = (r0[:, None] + torch.arange(CROP, device=device))[:, :, None]
        cols = (c0[:, None] + torch.arange(CROP, device=device))[:, None, :]
        xb = X[idx[:, None, None, None], torch.arange(3, device=device)[None, :, None, None],
               rows[:, None], cols[:, None]]
        yb, wb = Y[idx[:, None, None], rows, cols], W[idx[:, None, None], rows, cols]
        k = int(torch.randint(0, 4, (1,), device=device, generator=gen))
        flip = bool(torch.randint(0, 2, (1,), device=device, generator=gen))
        xb, yb, wb = (torch.rot90(t, k, dims=(-2, -1)) for t in (xb, yb, wb))
        if flip:
            xb, yb, wb = (torch.flip(t, dims=(-1,)) for t in (xb, yb, wb))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(xb)
        loss = (F.binary_cross_entropy_with_logits(logits.float(), yb, reduction="none") * wb).sum() / wb.sum()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if log and (it + 1) % 500 == 0:
            log(f"    iter {it + 1}/{ITERS} loss {loss.item():.4f}")
    model.eval()
    return model, norm


@torch.no_grad()
def predict(model, norm, d, device="cuda", batch=4):
    """Water probability per chip of an event; NaN outside valid pixels."""
    x = torch.from_numpy(_inputs(d["vv"], d["vh"], d["valid"], norm))
    out = np.empty(d["valid"].shape, dtype=np.float32)
    for s in range(0, len(x), batch):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x[s:s + batch].to(device))
        out[s:s + batch] = torch.sigmoid(logits.float()).cpu().numpy()
    out[~d["valid"]] = np.nan
    return out
