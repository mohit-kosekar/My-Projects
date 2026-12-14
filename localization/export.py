"""Export the actual trained TCN and build reproducible parity inputs."""

import json
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
import onnx
from simulation import make
from crossing import Detector, sequences, decode


def main():
    out = Path("results")
    torch.set_num_threads(1)
    model = Detector(True)
    model.load_state_dict(
        torch.load(out / "dual.pt", weights_only=True, map_location="cpu")
    )
    model.eval()
    inputs = sequences(make(50, 120))
    graph = out / "crossing.onnx"
    torch.onnx.export(
        model,
        inputs[:1],
        str(graph),
        input_names=["sensors"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(graph))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    rt = ort.InferenceSession(
        str(graph), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    pred = np.concatenate(
        [rt.run(None, {"sensors": x[None].numpy()})[0] for x in inputs]
    )
    with torch.no_grad():
        reference = model(inputs)
    error = float(np.abs(reference.numpy() - pred).max())
    threshold = json.loads((out / "metrics.json").read_text())["events"]["dual"][
        "threshold"
    ]
    expected = decode(reference, True, threshold)
    observed = decode(torch.from_numpy(pred), True, threshold)
    mismatches = int(np.count_nonzero(expected != observed))
    if error > 1e-4 or not np.isfinite(error) or mismatches:
        raise ValueError("Parity check failed")
    inputs.numpy().astype("<f4").tofile(out / "inputs.bin")
    reference.numpy().astype("<f4").tofile(out / "reference.bin")
    expected.astype("<i4").tofile(out / "events.bin")
    result = {
        "sessions": len(inputs),
        "max_logit_difference": error,
        "frame_decision_mismatches": mismatches,
    }
    print(result)
    (out / "onnx.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
