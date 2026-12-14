"""Optional retrieval-augmented generation with a local instruction model."""

import argparse
import json
from urllib.request import Request, urlopen
from main import Assistant


def generate(question, model="qwen2.5:0.5b"):
    source = Assistant().answer(question)
    if source["source"] is None:
        return source
    # Keep the citation outside the generated text. Return the evidence for review.
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0},
        "system": "Use only the supplied policy sentence. Answer briefly. If it does not answer the question, say you do not know.",
        "prompt": json.dumps({"question": question, "policy": source["answer"]}),
    }
    req = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=60) as response:
        answer = json.load(response)["response"]
    return {"answer": answer, "source": source["source"], "evidence": source["answer"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--model", default="qwen2.5:0.5b")
    args = parser.parse_args()
    print(json.dumps(generate(args.question, args.model), indent=2))
