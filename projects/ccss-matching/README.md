[All projects](../../README.md) / 06

# Literacy standards retrieval

**Which learning objectives best match a teacher’s short prompt?**

Rank six hand-written paraphrases of grade-three Common Core literacy objectives by cosine similarity. Return up to three positive matches and abstain when all terms are unknown.

## Result on synthetic examples

All seven fixture prompts placed the labeled objective first. The included example shows how a question about characters also retrieves a lower-ranked reading objective.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py ccss-matching
```

[Implementation](main.py) · [Recorded output](results.json)

## Limitations

The tiny corpus shares vocabulary with the prompts. Test on independently labeled passages and the full standards corpus before interpreting the ranking as generalizable.
