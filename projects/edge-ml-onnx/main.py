"""Export a logistic scoring function and check ONNX Runtime against sklearn."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression


def export(clf):
    nodes = [
        h.make_node("MatMul", ["x", "weights"], ["dot"]),
        h.make_node("Add", ["dot", "bias"], ["logits"]),
        h.make_node("Sigmoid", ["logits"], ["p"]),
    ]
    graph = h.make_graph(
        nodes,
        "binary_edge_score",
        [h.make_tensor_value_info("x", T.FLOAT, [None, 3])],
        [h.make_tensor_value_info("p", T.FLOAT, [None, 1])],
        [
            nh.from_array(clf.coef_.T.astype("float32"), "weights"),
            nh.from_array(clf.intercept_.astype("float32"), "bias"),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    return model


def run(write=False):
    rng = np.random.default_rng(53)
    x = rng.normal(size=(1200, 3)).astype("float32")
    y = x[:, 0] + x[:, 1] * 0.6 - x[:, 2] + rng.normal(size=len(x)) > 0
    clf = LogisticRegression().fit(x[:1000], y[:1000])
    model = export(clf)
    if write:
        onnx.save(model, Path(__file__).with_name("model.onnx"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )
    out = session.run(None, {"x": x[1000:]})[0].ravel()
    ref = clf.predict_proba(x[1000:])[:, 1]
    if write:
        import json

        Path(__file__).with_name("parity.json").write_text(
            json.dumps(
                [{"x": a.tolist(), "p": float(b)} for a, b in zip(x[1000:], ref)]
            )
        )
    error = float(np.max(abs(ref - out)))
    if error > 1e-5:
        raise ValueError("Export drift exceeds tolerance")
    return {
        "examples": len(out),
        "max_abs_error": round(error, 9),
        "decision_mismatches": int(np.sum((out > 0.5) != (ref > 0.5))),
        "reference_1_0_minus1": round(float(clf.predict_proba([[1, 0, -1]])[0, 1]), 7),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
