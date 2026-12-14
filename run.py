"""Execute a selected experiment, the core suite, or the complete portfolio."""

from pathlib import Path
import argparse, json, runpy, os

ROOT = Path(__file__).resolve().parent
PROJECTS = {f.parent.name: f for f in sorted((ROOT / "projects").glob("*/main.py"))}
EXTRA = {
    "clinical-entities",
    "edge-ml-onnx",
    "gpt2-bert",
    "chronic-risk",
    "hospital-demand",
}


def run(name):
    return runpy.run_path(str(PROJECTS[name]))["run"]()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", choices=["all", "core", *PROJECTS], default="core", nargs="?"
    )
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    names = {"all": PROJECTS, "core": sorted(PROJECTS.keys() - EXTRA)}.get(
        args.project, [args.project]
    )
    for name in names:
        print(json.dumps({name: run(name)}, indent=2, allow_nan=False), flush=True)
