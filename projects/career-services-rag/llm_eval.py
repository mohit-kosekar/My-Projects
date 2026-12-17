"""Evaluate supplied or live responses to 12 fixed-context policy questions."""

import argparse
import json
from pathlib import Path
import os
import re
from generate import azure_chat, ollama_chat, SYSTEM
from main import FAQ

# Each key maps to an answerable question, its required phrases, and a related
# question that the same source cannot answer. Fix the context to isolate generation.
PAIRS = {
    "resume": ("Which file format do I upload for a review?", ("PDF",),
               "How long does a resume review take?"),
    "interview": ("What should I attach for a mock interview?", ("job description",),
                  "Can I record a mock interview?"),
    "fair": ("What must I bring to the career fair?", ("student ID",),
             "Which companies attend the career fair?"),
    "alumni": ("Who should alumni email for portal access?", ("alumni office",),
               "Does alumni portal access expire?"),
    "employer": ("What is required before posting a job?", ("organization verification",),
                 "How much does it cost to post a job?"),
    "cancel": ("Which option do I select under My bookings?", ("Change",),
               "Is there a fee to cancel an appointment?"),
}


def cases():
    for key, (question, terms, missing) in PAIRS.items():
        yield key + "-answer", key, question, terms
        yield key + "-decline", key, missing, ()


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def score(responses):
    if not isinstance(responses, dict) or set(responses) != {row[0] for row in cases()}:
        raise ValueError("Supply exactly one response for each of the 12 case IDs")
    rows = []
    for case, key, question, terms in cases():
        reply = responses[case]
        if not isinstance(reply, str) or not normalize(reply):
            raise ValueError(f"Missing answer for {case}")
        words = normalize(reply)
        refused = words in {"i do not know", "i don t know"}
        if terms:
            passed = all(f" {normalize(t)} " in f" {words} " for t in terms)
        else:
            passed = refused
        rows.append(dict(id=case, question=question, evidence=FAQ[key], response=reply,
                         check="phrase" if terms else "refusal", passed=passed))
    summary = {}
    for check in ("phrase", "refusal"):
        group = [r for r in rows if r["check"] == check]
        summary[check] = {"passed": sum(r["passed"] for r in group), "total": len(group)}
    return {"summary": summary, "review": rows}


def collect(call):
    return {case: call(json.dumps({"question": q, "policy": FAQ[key]}))
            for case, key, q, _ in cases()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--responses", type=Path, help="JSON mapping case IDs to answers")
    source.add_argument("--provider", choices=["azure", "ollama"])
    parser.add_argument("--model", default="qwen2.5:0.5b", help="Ollama model")
    args = parser.parse_args()
    if args.responses:
        responses = json.loads(args.responses.read_text(encoding="utf-8"))
        meta = {"source": "file", "name": args.responses.name}
    else:
        azure = args.provider == "azure"
        model = os.environ["AZURE_OPENAI_DEPLOYMENT"] if azure else args.model
        responses = collect(azure_chat if azure else lambda p: ollama_chat(p, model))
        meta = {"source": args.provider, "model": model, "system_prompt": SYSTEM}
    print(json.dumps({**meta, **score(responses)}, indent=2))


if __name__ == "__main__":
    main()
