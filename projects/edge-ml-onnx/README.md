[All projects](../../README.md) / 04

# Python to .NET edge inference

**Does a deployed scoring model make the same decisions as its training pipeline?**

Train logistic regression on 1,000 synthetic vectors, export the weight matrix, bias and sigmoid as an ONNX graph, then compare ONNX Runtime with scikit-learn. A .NET console app consumes the same graph and Python reference vectors.

## Result on synthetic examples

All 200 decisions matched in Python and C# at a 0.5 threshold. The maximum absolute probability error was below 0.0000001. The parity check fails above 0.00001 or on a changed decision.

## Reproduce

From the repository root with Python 3.12, install the full environment once.

```bash
python -m pip install -r requirements-all.txt
python run.py edge-ml-onnx
```

[Implementation](main.py) · [Recorded output](results.json)

## Reproduce the C# check

With the .NET 8 SDK installed, run these commands from the repository root.

```bash
cd projects/edge-ml-onnx
python -c "from main import run; print(run(write=True))"
dotnet run
```

Both generated files are ignored by Git. The first .NET run restores Microsoft.ML.OnnxRuntime from NuGet.

## Limitations

Numerical parity is only one deployment check. This experiment uses a small dense model on CPU and does not measure device latency, memory or power.
