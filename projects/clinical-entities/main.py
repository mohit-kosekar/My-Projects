"""Span matching and local negation on fictional clinical sentences."""

import spacy
from spacy.matcher import PhraseMatcher

TERMS = {
    "symptom": ["fever", "dry cough", "fatigue", "pain"],
    "condition": ["asthma", "migraine"],
    "medicine": ["ibuprofen", "metformin"],
}
CASES = [
    ("No fever but dry cough.", {("dry cough", "symptom")}),
    ("Denies fatigue. History of asthma.", {("asthma", "condition")}),
    ("Taking metformin. No pain.", {("metformin", "medicine")}),
    ("Migraine and fatigue.", {("migraine", "condition"), ("fatigue", "symptom")}),
    ("No dry cough or fever.", set()),
    ("Fever resolved yesterday.", set()),
    ("Reports pain without fatigue.", {("pain", "symptom")}),
]


def extractor():
    nlp = spacy.blank("en")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    for label, words in TERMS.items():
        matcher.add(label, [nlp.make_doc(w) for w in words])

    def extract(text, negation=True):
        doc = nlp(text)
        result = set()
        for key, start, end in matcher(doc):
            if negation:
                for token in reversed(doc[max(0, start - 5) : start]):
                    if token.is_punct or token.lower_ == "but":
                        break
                    if token.lower_ in {"no", "denies", "without"}:
                        break
                else:
                    token = None
                if token is not None and token.lower_ in {"no", "denies", "without"}:
                    continue
            result.add((doc[start:end].text.lower(), nlp.vocab.strings[key]))
        return result

    return extract


def run():
    extract = extractor()

    def score(rule):
        tp = fp = fn = 0
        for text, gold in CASES:
            found = extract(text, rule)
            tp += len(found & gold)
            fp += len(found - gold)
            fn += len(gold - found)
        return {
            "f1": round(2 * tp / (2 * tp + fp + fn), 3),
            "false_positives": fp,
            "misses": fn,
        }

    return {"dictionary": score(False), "negation_window": score(True)}


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
