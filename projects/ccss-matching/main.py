"""Standards retrieval on paraphrased, illustrative literacy examples."""

from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

STANDARDS = {
    "RL.3.1": "Use details from the story to ask and answer questions about the text.",
    "RL.3.3": "Describe character feelings and explain how their actions affect the plot.",
    "RI.3.2": "Identify the central idea of an informational passage using supporting details.",
    "W.3.1": "Write an opinion and support your viewpoint with reasons.",
    "W.3.3": "Write a narrative with a sequence of events and dialogue.",
    "L.3.1": "Apply English grammar rules for nouns, verbs and adjectives.",
}


def rank(query, k=3):
    if not 1 <= k <= len(STANDARDS):
        raise ValueError("Invalid number of matches")
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    corpus = vec.fit_transform(STANDARDS.values())
    scores = (corpus @ vec.transform([query]).T).toarray().ravel()
    return [
        (list(STANDARDS)[i], round(float(scores[i]), 3))
        for i in np.argsort(-scores)[:k]
        if scores[i] > 0
    ]


def run():
    tests = [
        ("Identify supporting details and the central idea", "RI.3.2"),
        ("How do the actions of a character change a story?", "RL.3.3"),
        ("Write reasons to support an opinion", "W.3.1"),
        ("Write a story with dialogue", "W.3.3"),
        ("Use nouns and verbs", "L.3.1"),
        ("What evidence in the book supports your answer?", "RL.3.1"),
        ("Explain protagonist motivation", "RL.3.3"),
    ]
    ranks = []
    for q, label in tests:
        candidates = [k for k, _ in rank(q)]
        ranks.append(candidates.index(label) + 1 if label in candidates else 0)
    return {
        "queries": len(tests),
        "hits_at_3": sum(i > 0 for i in ranks),
        "mrr_at_3": round(sum(1 / i for i in ranks if i) / len(ranks), 3),
        "sample": rank(tests[1][0]),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
