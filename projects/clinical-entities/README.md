[All projects](../../README.md) / 05

# Clinical text extraction

**Can a phrase matcher distinguish an affirmed symptom from a negated mention?**

A spaCy phrase matcher extracts symptoms, conditions and medications. A second pass checks the five preceding tokens for negation, stopping at punctuation or a contrast word. Scoring compares unique term-label pairs per sentence.

## Result on synthetic examples

On seven fictional examples the negation rule reduced false positives from seven to one. F1 rose from 0.632 to 0.923. It still treats a resolved fever as active.

## Reproduce

From the repository root with Python 3.12, install the full environment once.

```bash
python -m pip install -r requirements-all.txt
python run.py clinical-entities
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

This is a narrowly scoped language exercise. It cannot support clinical use. Historical mentions, family history and complex negation require much broader annotation.
