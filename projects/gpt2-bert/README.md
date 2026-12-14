[All projects](../../README.md) / 11

# Tiny GPT-2 and BERT

**How do next-token prediction and bidirectional classification differ?**

Train one-layer GPT-2 and BERT architectures from random weights using a small word vocabulary and CPU-only PyTorch. Hold the noun shipment out of both training sets. Generate two tokens greedily and classify four examples.

## Result on synthetic examples

GPT-2 continued the prompt with “arrives today”. BERT classified four of four examples correctly. The saved results also report starting and ending training losses.

## Reproduce

From the repository root with Python 3.12, install the full environment once.

```bash
python -m pip install -r requirements-all.txt
python run.py gpt2-bert
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The examples reuse adjectives and sentence structure. Four correct predictions demonstrate the pipeline only. No pretrained weights or external downloads are needed after installation.
