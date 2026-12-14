from pathlib import Path
import json
import torch
from simulation import make
from crossing import compare
from positioning import fit_residual


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = make(10, 900)
    valid = make(20, 300)
    tests = {"standard": make(30, 600), "stress": make(40, 600, stress=True)}
    out = Path("results")
    out.mkdir(exist_ok=True)
    position = {
        name: fit_residual(train, valid, tests, reduced)
        for name, reduced in [("geometry_only", True), ("sensor_features", False)]
    }
    print(position, flush=True)
    events, model = compare(train, valid, tests)
    print(events, flush=True)
    results = {"position": position, "events": events}
    (out / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    torch.save(model.state_dict(), out / "dual.pt")


if __name__ == "__main__":
    main()
