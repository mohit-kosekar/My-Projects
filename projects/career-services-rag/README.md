[All projects](../../README.md) / 02

# Career services assistant

**When should a student FAQ bot decline to answer?**

The assistant indexes six fictional policies with TF-IDF, expands two common synonyms, and rejects low scores or close matches. Its default answer quotes the selected policy. The optional generation adapter sends only that passage and the question to a local model and attaches the citation independently.

## Result on synthetic examples

The retrieval and refusal check passed 9 of 10 hand-written cases. The question about identification for a flight incorrectly retrieved the career fair policy because both contain ID.

## Reproduce

From the repository root with Python 3.12, install the core environment once.

```bash
python -m pip install -r requirements.txt
python run.py career-services-rag
```

[Implementation](main.py) · [Recorded output](results.json)

## Try a question

From this folder, run `python -c "from main import Assistant; print(Assistant().answer('How can I book a mock interview?'))"`.

For optional local generation, start Ollama with a locally available instruction model and run `python generate.py "How do I request a CV review?" --model qwen2.5:0.5b`. The adapter uses the local loopback address. Its tests use a mocked response. The reported score covers retrieval and refusal only. This independent exercise uses fictional policies and has no university affiliation.

## Limitations

This small set diagnoses behavior. It cannot establish answer quality on student traffic. Measure false answers on ambiguous and out-of-domain questions separately before deploying.
