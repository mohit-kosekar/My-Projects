"""Cited, extractive answers for a fictional student career center."""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

FAQ = {
    "resume": "For a resume review, upload a PDF under Documents and request written feedback.",
    "interview": "Book a mock interview from Appointments and attach the job description.",
    "fair": "For the career fair, register under Events and bring your student ID.",
    "alumni": "Alumni can request portal access by emailing the alumni office.",
    "employer": "Employers can post a job through the employer portal after organization verification.",
    "cancel": "To cancel or reschedule an appointment, open My bookings and select Change.",
}


def normalize(q):
    return re.sub(
        r"\bcv\b",
        "resume",
        q.lower()
        .replace("résumé", "resume")
        .replace("practice interview", "mock interview"),
    )


class Assistant:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.index = self.vectorizer.fit_transform(list(FAQ.values()))

        self.terms = self.vectorizer.build_analyzer()
        self.policy_terms = [set(self.terms(text)) for text in FAQ.values()]

    def answer(self, q, threshold=0.19, min_terms=2):
        scores = (
            (self.index @ self.vectorizer.transform([normalize(q)]).T).toarray().ravel()
        )
        best, other = np.argsort(scores)[-2:][::-1]
        common = self.policy_terms[best].intersection(self.terms(normalize(q)))
        overlap = sum(" " not in term for term in common)
        if (scores[best] < threshold or scores[best] - scores[other] < 0.07
                or overlap < min_terms):
            return {
                "answer": "I need more information. Please ask the career center.",
                "source": None,
            }
        key = list(FAQ)[best]
        return {"answer": FAQ[key], "source": key}


def run():
    """Retain the original 10-case benchmark for baseline comparisons."""
    queries = [
        ("How can I get a CV review?", "resume"),
        ("Request a practice interview", "interview"),
        ("Can I reschedule my appointment?", "cancel"),
        ("How do alumni log in?", "alumni"),
        ("Register for the career fair", "fair"),
        ("Employers post a job", "employer"),
        ("Can I get a scholarship?", None),
        ("What are the library hours?", None),
        ("Do I need an ID for a flight?", None),
        ("Which jobs pay most?", None),
    ]
    bot = Assistant()
    guessed = [bot.answer(q, min_terms=1)["source"] for q, _ in queries]
    return {
        "cases": len(queries),
        "correct": sum(g == a for g, (_, a) in zip(guessed, queries)),
        "wrong_answers": [q for g, (q, a) in zip(guessed, queries) if g != a],
        "example": bot.answer(queries[0][0], min_terms=1),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2, allow_nan=False))
