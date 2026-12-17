[All projects](../../README.md) · [Retrieval](main.py) · [LLM adapters](generate.py) · [48-question evaluation](evaluation.json) · [Tests](../../tests/test_rag.py)

# Career services assistant with Azure OpenAI and Ollama support

**When should a retrieval-augmented generation (RAG) system decline a question?** A student asks whether they need ID for a flight. A campus policy mentions bringing ID to a career fair. A single shared term was enough for the original retriever to return the wrong policy.

This Python prototype uses six fictional policies. It runs offline by default. Optional generation uses either an Azure OpenAI chat deployment or a local Ollama model. The evaluation below measures the retrieval decision before any model call.

## What changed

1. Normalize common terms such as CV and résumé. Rank policies with scikit-learn TF-IDF unigram and bigram similarity.
2. Require a score of at least 0.19 and a margin of at least 0.07 over the runner-up. The stricter rule also requires two distinct matching words after stop-word removal.
3. Decline weak matches before calling a model. For accepted questions, pass one policy with the question and return the source ID and original passage separately from generated text.

| Example question | Original | Stricter |
| --- | --- | --- |
| How do I request written feedback on my CV? | Résumé policy | Résumé policy |
| Do I need ID to rent a car? | Career fair policy | Decline |
| How do I cancel? | Cancellation policy | Decline |
| Is there a fee to cancel an appointment? | Cancellation policy | Cancellation policy |

## Paired offline experiment

The [evaluation script](evaluate.py) runs both rules on the same 48 hand-written questions. The policy collection, scoring method and thresholds stay fixed. Only the minimum word overlap changes.

| Decision | One word | Two words |
| --- | ---: | ---: |
| Correct policy on 24 answerable questions | 24 | 21 |
| Incorrect retrieval on 24 questions that warranted a decline | 15 | 6 |
| Correct decisions overall | 33/48 | 39/48 |

**Tradeoff.** The stricter rule cut incorrect retrievals by 60% while declining three additional answerable questions. I chose it as the default because an irrelevant policy can mislead a student. A useful next step is to ask a clarifying question when the request is short.

**Remaining failure.** All six questions about missing details passed both rules. For example, the cancellation policy explains how to cancel but says nothing about fees. A relevant citation alone cannot establish that the answer is supported. The next evaluation should score generated claims against their evidence on a separate test set.

These are diagnostic examples. They do not measure production traffic, model answer quality or deployed Azure performance.

## Reproduce locally

From the repository root with Python 3.12, run the following commands. No API key is required.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_rag.py' -v
cd projects/career-services-rag
python evaluate.py
python -c "from main import Assistant; print(Assistant().answer('How can I book a mock interview?'))"
```

The [original ten questions](results.json) remain available through `python main.py` for comparison with the initial baseline. The expanded experiment reports every question and decision in [evaluation.json](evaluation.json).

## Optional generation

**Azure OpenAI.** Configure an existing chat deployment using environment variables supplied through your shell or secret manager. Set `AZURE_OPENAI_RESOURCE` to the resource name alone, `AZURE_OPENAI_DEPLOYMENT` to the deployment name and `AZURE_OPENAI_API_KEY` to its key. Keep keys out of source control. This explicit option sends accepted questions and their policy passages to Azure and may incur charges.

```bash
python generate.py "How do I request a CV review?" --provider azure
```

The adapter uses the [Azure OpenAI v1 chat completions API](https://learn.microsoft.com/en-us/azure/foundry/openai/latest). Offline tests simulate HTTP responses and check request construction, evidence, rejection before network access and error handling. A live Azure deployment has not been tested.

**Ollama.** With Ollama running locally and the specified model installed, use the following command.

```bash
python generate.py "How do I request a CV review?" --provider ollama --model qwen2.5:0.5b
```

The local adapter also uses simulated responses in tests. This independent project has no university affiliation.

## LLM evaluation and prompt engineering

The retrieval experiment found six cases in which the right topic led to a policy with no answer. To isolate the model's decision, [the answer evaluation harness](llm_eval.py) supplies a fixed policy for two questions. One asks for a fact in the text. The other asks for a missing detail. The system prompt tells the model to answer from the policy or reply with “I do not know.”

Across six policies, the script checks six answers for required phrases and six refusals for an exact response after punctuation and case normalization. The review output pairs each question, passage and reply. A phrase can appear in an incorrect answer, and a valid paraphrase can miss a phrase. Review the full responses before interpreting a score as factual accuracy.

To test the scorer offline, run this command from this directory.

```bash
python llm_eval.py --responses example_responses.json
```

These are hand-written test fixtures. The scorer should flag two deliberate mistakes, an invented turnaround time and an incorrect cancellation instruction. The [regression tests](../../tests/test_llm_eval.py) verify both failures. No live model results are claimed.

To collect model responses using the setup above, choose one command. Each run makes 12 requests. The Azure option may incur charges. The commands save the model identifier, system prompt and per-question output locally.

```bash
python llm_eval.py --provider ollama --model qwen2.5:0.5b > ollama-report.json
python llm_eval.py --provider azure > azure-report.json
```
