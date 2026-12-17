"""Paired retrieval evaluation on fictional, hand-written policy questions."""

import json
from main import Assistant

# Three direct questions and one short paraphrase per policy.
CASES = {
    "resume": [
        "How do I request written feedback on my CV?",
        "Where do I upload a PDF for a résumé review?",
        "Can I submit my resume under Documents?",
        "How do I upload my CV?",
    ],
    "interview": [
        "Where do I book a practice interview?",
        "Do I attach a job description for my mock interview?",
        "Can I book a mock interview from Appointments?",
        "How do I book interview practice?",
    ],
    "fair": [
        "Where do I register for the career fair?",
        "Should I bring student ID to the fair?",
        "Are career fair signups under Events?",
        "What should I bring to the fair?",
    ],
    "alumni": [
        "How do alumni request portal access?",
        "Can I email the alumni office for portal access?",
        "Who handles alumni accounts?",
        "How do graduates request portal access?",
    ],
    "employer": [
        "How do employers post a job?",
        "Can we post jobs through the employer portal?",
        "Is organization verification required to post a job?",
        "How do employers create a listing?",
    ],
    "cancel": [
        "How can I reschedule an appointment?",
        "Where is Change in My bookings?",
        "Can I cancel from My bookings?",
        "How do I cancel?",
    ],
    "unsupported": [
        "Can I upload a photo to the library?",
        "Where is the financial aid office?",
        "Do I need ID to rent a car?",
        "Can I cancel my meal plan?",
        "Is this a fair price for a laptop?",
        "Can alumni get free parking?",
        "Where do I book a study room?",
        "Can I register for calculus?",
        "How do I change my address?",
        "Can I request a transcript?",
        "When will my job pay me?",
        "Can I attach a PDF to my housing form?",
    ],
    # Hard negatives share several words with a policy but ask for missing facts.
    "missing_detail": [
        "How long does a resume review take?",
        "Can I record a mock interview?",
        "Which companies attend the career fair?",
        "Does alumni portal access expire?",
        "How much does it cost to post a job?",
        "Is there a fee to cancel an appointment?",
    ],
    "underspecified": [
        "How does the portal work?",
        "What is the process?",
        "Where do I sign in?",
        "What are my options?",
        "Can you help me?",
        "Who can I contact?",
    ],
}


def evaluate():
    bot = Assistant()
    report = {}
    for minimum in (1, 2):
        rows = []
        for label, queries in CASES.items():
            target = None if label in ("unsupported", "underspecified", "missing_detail") else label
            for question in queries:
                prediction = bot.answer(question, min_terms=minimum)["source"]
                rows.append(dict(question=question, group=label, expected=target, selected=prediction))
        supported = [r for r in rows if r["expected"] is not None]
        reject = [r for r in rows if r["expected"] is None]
        report[f"min_terms_{minimum}"] = {
            "questions": len(rows),
            "supported": len(supported),
            "correct_sources": sum(r["selected"] == r["expected"] for r in supported),
            "should_decline": len(reject),
            "false_answers": sum(r["selected"] is not None for r in reject),
            "cases": rows,
        }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
