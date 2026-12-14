"""Causal crossing detection. Direction is +1 on entry and -1 on exit."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from simulation import HZ, KINDS


def truth(xy):
    side = (xy[..., 1] >= 0).astype(int)
    return np.diff(side, axis=1, prepend=side[:, :1])


def sequences(batch):
    return torch.from_numpy(batch.features).transpose(1, 2).contiguous()


class Causal(nn.Module):
    def __init__(self, c_in, c_out, dilation):
        super().__init__()
        self.left = dilation * 2
        self.conv = nn.Conv1d(c_in, c_out, 3, dilation=dilation)

    def forward(self, x):
        return F.silu(self.conv(F.pad(x, (self.left, 0))))


class Detector(nn.Module):
    def __init__(self, dual):
        super().__init__()
        self.dual = dual
        self.layers = nn.Sequential(
            Causal(11, 32, 1), Causal(32, 32, 2), Causal(32, 32, 4), Causal(32, 32, 8)
        )
        self.output = nn.Conv1d(32, 2 if dual else 3, 1)

    def forward(self, x):
        return self.output(self.layers(x))


def train_model(batch, dual, epochs=23):
    torch.manual_seed(113)
    model = Detector(dual)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    x = sequences(batch)
    event = truth(batch.xy)
    # A positive target lasts from the crossing frame through four subsequent frames.
    sustained = np.zeros_like(event)
    for offset in range(5):
        sustained[:, offset:] += event[:, : event.shape[1] - offset]
    labels = torch.as_tensor(sustained)
    for _ in range(epochs):
        for idx in torch.randperm(len(x)).split(64):
            out = model(x[idx])
            target = labels[idx]
            valid = target != 0
            if dual:
                loss = F.binary_cross_entropy_with_logits(
                    out[:, 0], valid.float(), pos_weight=torch.tensor(16.0)
                )
                if valid.any():
                    loss = loss + 0.5 * F.binary_cross_entropy_with_logits(
                        out[:, 1][valid], (target[valid] > 0).float()
                    )
            else:
                classes = torch.where(target < 0, 2, target)
                loss = F.cross_entropy(
                    out, classes, weight=torch.tensor([1.0, 16.0, 16.0])
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def decode(logits, dual, threshold):
    if dual:
        p = torch.sigmoid(logits[:, 0]).numpy()
        sign = np.where(logits[:, 1].numpy() > 0, 1, -1)
    else:
        prob = logits.softmax(1).numpy()
        p = 1 - prob[:, 0]
        sign = np.where(prob[:, 1] > prob[:, 2], 1, -1)
    hits = p >= threshold
    # Confirm two consecutive frames and suppress retriggers for one second.
    alarms = np.zeros_like(sign)
    last = np.full(len(sign), -HZ)
    for t in range(1, p.shape[1]):
        fire = (
            hits[:, t]
            & hits[:, t - 1]
            & (sign[:, t] == sign[:, t - 1])
            & (t - last >= HZ)
        )
        alarms[fire, t] = sign[fire, t]
        last[fire] = t
    return alarms


def baseline(batch, margin):
    y = batch.geometry[:, :, 1]
    state = np.zeros(len(y), int)
    alarms = np.zeros_like(y, int)
    for t in range(y.shape[1]):
        state_next = np.where(abs(y[:, t]) > margin, np.sign(y[:, t]), state)
        changed = (state != 0) & (state != state_next)
        alarms[changed, t] = state_next[changed]
        state = state_next
    return alarms


def evaluate(batch, pred, tol=6):
    """One true event at most per session. A wrong direction is a miss plus a false alarm."""
    expected = truth(batch.xy)
    if (np.count_nonzero(expected, axis=1) > 1).any():
        raise ValueError("Expected at most one true event per session")
    ntrue = np.count_nonzero(expected, axis=1)
    npred = np.count_nonzero(pred, axis=1)
    when = np.argmax(abs(expected), axis=1)
    direction = expected.sum(1)
    delta = np.arange(pred.shape[1])[None, :] - when[:, None]
    match = (
        (direction[:, None] != 0)
        & (pred == direction[:, None])
        & (delta >= 0)
        & (delta <= tol)
    )
    detected = match.any(1)
    success = (detected == (ntrue == 1)) & (npred == ntrue)
    delay = (np.argmax(match, axis=1) - when)[detected] / HZ
    tp = int(detected.sum())
    denom = int(npred.sum() + ntrue.sum())
    metrics = dict(
        exact_sessions=int(success.sum()),
        sessions=len(pred),
        true_events=int(ntrue.sum()),
        matched=tp,
        missed=int(ntrue.sum()) - tp,
        extra_alarms=int(npred.sum()) - tp,
        event_f1=round(2 * tp / max(1, denom), 4),
        median_delay_s=round(float(np.median(delay)), 3) if len(delay) else None,
        false_entry_sessions=int(((direction != 1) & (pred == 1).any(1)).sum()),
        nonentry_sessions=int((direction != 1).sum()),
        errors_by_case={
            k: int((~success & (batch.kind == i)).sum()) for i, k in enumerate(KINDS)
        },
    )
    return metrics, success


def compare(train, valid, tests):
    report = {}
    dual_model = None
    exact = {k: {} for k in tests}
    for name in ["geometry", "single", "dual"]:
        dual = name == "dual"
        if name == "geometry":
            levels = np.arange(0.1, 1, 0.05)

            def prepare(batch):
                return lambda t: baseline(batch, t)

        else:
            model = train_model(train, dual)
            if dual:
                dual_model = model
            levels = np.arange(0.1, 0.96, 0.05)

            def prepare(batch):
                with torch.no_grad():
                    logits = model(sequences(batch))
                return lambda t: decode(logits, dual, t)

        valid_predict = prepare(valid)

        def rank(t):
            m, _ = evaluate(valid, valid_predict(t))
            return m["event_f1"], m["exact_sessions"]

        best = float(max(levels, key=rank))
        report[name] = {"threshold": round(best, 3)}
        for key, batch in tests.items():
            pred = prepare(batch)(best)
            m, success = evaluate(batch, pred)
            m["event_f1_by_deadline"] = {
                str(t / HZ): evaluate(batch, pred, t)[0]["event_f1"] for t in (3, 6, 10)
            }
            report[name][key] = m
            exact[key][name] = success
    report["dual_minus_single"] = {}
    for key, scores in exact.items():
        diff = 100 * (scores["dual"].astype(float) - scores["single"])
        draws = np.random.default_rng(33).choice(diff, (2000, len(diff))).mean(1)
        report["dual_minus_single"][key] = dict(
            points=round(float(diff.mean()), 2),
            ci95=np.quantile(draws, [0.025, 0.975]).round(2).tolist(),
        )
    return report, dual_model
