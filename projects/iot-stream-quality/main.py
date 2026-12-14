"""Replay sensor packets with deduplication and a per-device watermark."""

from collections import Counter, defaultdict
import random


def replay(packets, lateness=3):
    latest = {}
    seen = defaultdict(set)
    stats = Counter(accepted=0, late=0, duplicate=0)
    for device, seq in packets:
        high = latest.get(device, seq)
        if seq < high - lateness:
            stats["late"] += 1
            continue
        if seq in seen[device]:
            stats["duplicate"] += 1
            continue
        latest[device] = max(seq, high)
        seen[device].add(seq)
        seen[device] = {s for s in seen[device] if s >= latest[device] - lateness}
        stats["accepted"] += 1
    return dict(stats)


def run():
    rng = random.Random(105)
    arrivals = []
    for i in range(300):
        for device in ["A", "B", "C"]:
            if rng.random() < 0.05:
                continue
            arrivals.append((i + rng.expovariate(0.7), device, i))
            if rng.random() < 0.08:
                arrivals.append((i + 2, device, i))
    events = [(d, i) for _, d, i in sorted(arrivals)]
    return {
        "received": len(events),
        "unique_sent": len(set(events)),
        "missing_at_source": 900 - len(set(events)),
        "strict": replay(events, 0),
        "grace_3": replay(events, 3),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
