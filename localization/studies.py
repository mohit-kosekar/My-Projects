"""Run all evidence checks or a single study and record the inputs for each."""

import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path

STUDIES = {
    "array_benchmark": ["array_benchmark.py"],
    "presence": ["presence.py", "simulation.py"],
    "motion": ["motion.py", "simulation.py"],
    "quality": ["quality.py", "rules.json", "simulation.py"],
    "evaluation": ["evaluation.py"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=[*STUDIES, "all"], default="all", nargs="?")
    name = parser.parse_args().study
    root = Path(__file__).resolve().parent
    results = root / "results"
    results.mkdir(exist_ok=True)
    for key in STUDIES if name == "all" else [name]:
        data = importlib.import_module(key).experiment()
        source = {
            p: sha256((root / p).read_bytes()).hexdigest()
            for p in STUDIES[key] + ["studies.py", "requirements.txt"]
        }
        payload = {"inputs_sha256": source, "metrics": data}
        (results / (key + ".json")).write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )
        print(key, json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
