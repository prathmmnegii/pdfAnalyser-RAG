"""Pipeline stage 3: Groq generation and local fallback analysis."""

from __future__ import annotations

import os
import re
from typing import Dict, List

from config import DEFAULT_GROQ_MODEL
from vector_store import VectorDatabase, format_context


def groq_completion(
    instruction: str,
    context: str,
    api_key: str | None = None,
) -> str | None:
    """Generate a grounded answer using Groq."""
    api_key = api_key or os.getenv("GROQ_API_KEY")

    if not api_key:
        return None

    try:
        from groq import Groq

        model = os.getenv(
            "GROQ_MODEL",
            DEFAULT_GROQ_MODEL,
        ).strip()

        # Automatically replace old OpenAI model names.
        if model in {
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4-turbo",
        }:
            model = DEFAULT_GROQ_MODEL

        client = Groq(
            api_key=api_key
        )

        response = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a precise resume and PDF analyst. "
                        "Use only the supplied document context. "
                        "Do not invent names, dates, employers, skills, "
                        "metrics, or conclusions. If evidence is missing, "
                        "say that it is not stated in the document. "
                        "Give direct, useful answers and cite page numbers."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{instruction}\n\n"
                        f"Document context:\n{context}"
                    ),
                },
            ],
        )

        return (
            response.choices[0].message.content
            or "No answer was generated."
        )

    except Exception as exc:
        return f"GROQ_ERROR: {exc}"


def _sentences(
    results: List[Dict],
) -> List[tuple[str, int]]:
    output: List[tuple[str, int]] = []
    seen = set()

    for result in results:
        sentences = re.split(
            r"(?<=[.!?])\s+",
            result["text"],
        )

        for sentence in sentences:
            clean = sentence.strip(
                " -•\n\t"
            )

            normalized = re.sub(
                r"\s+",
                " ",
                clean,
            ).lower()

            if (
                len(clean) >= 25
                and normalized not in seen
            ):
                output.append(
                    (
                        clean,
                        result["page"],
                    )
                )

                seen.add(normalized)

    return output


def local_answer(
    question: str,
    vector_db: VectorDatabase,
) -> str:
    """Create an extractive answer if Groq is unavailable."""
    results = vector_db.search(
        question,
        top_k=6,
    )

    query_words = set(
        re.findall(
            r"[a-zA-Z0-9+#./-]+",
            question.lower(),
        )
    )

    candidates = []

    for sentence, page in _sentences(results):
        sentence_words = set(
            re.findall(
                r"[a-zA-Z0-9+#./-]+",
                sentence.lower(),
            )
        )

        overlap = len(
            query_words.intersection(
                sentence_words
            )
        )

        candidates.append(
            (
                overlap,
                len(sentence_words),
                sentence,
                page,
            )
        )

    candidates.sort(
        key=lambda item: (
            item[0],
            item[1],
        ),
        reverse=True,
    )

    useful = [
        item
        for item in candidates
        if item[0] > 0
    ][:4]

    if not useful:
        useful = candidates[:3]

    if not useful:
        return (
            "I could not find enough readable text "
            "to answer that question."
        )

    return "\n".join(
        [
            "### Answer",
            "Based on the uploaded document:",
            "\n".join(
                f"- {sentence} *(Page {page})*"
                for _, _, sentence, page in useful
            ),
        ]
    )


def answer_question(
    question: str,
    vector_db: VectorDatabase,
    api_key: str | None = None,
) -> tuple[str, str | None]:
    """Retrieve context and answer a document question."""
    results = vector_db.search(
        question,
        top_k=6,
    )

    generated = groq_completion(
        (
            f"Question: {question}\n\n"
            "Answer the user's question directly in 3–6 concise "
            "sentences. Use the document context as evidence and "
            "cite page numbers. If the answer is not stated, say "
            "so instead of guessing."
        ),
        format_context(results),
        api_key=api_key,
    )

    if (
        generated
        and not generated.startswith("GROQ_ERROR:")
    ):
        return generated, None

    error = (
        generated
        if generated
        else None
    )

    return (
        local_answer(
            question,
            vector_db,
        ),
        error,
    )


def resume_fallback(
    full_text: str,
) -> str:
    """Generate resume feedback without Groq."""
    text = full_text.lower()

    sections = {
        "Contact information": any(
            term in text
            for term in [
                "@",
                "linkedin",
                "github",
                "phone",
                "mobile",
            ]
        ),
        "Summary / objective": any(
            term in text
            for term in [
                "summary",
                "objective",
                "profile",
            ]
        ),
        "Experience": any(
            term in text
            for term in [
                "experience",
                "employment",
                "work history",
            ]
        ),
        "Education": (
            "education" in text
            or "academic" in text
        ),
        "Skills": any(
            term in text
            for term in [
                "skills",
                "technologies",
                "technical",
            ]
        ),
        "Projects": "project" in text,
        "Achievements / certifications": any(
            term in text
            for term in [
                "achievement",
                "award",
                "certification",
            ]
        ),
    }

    action_words = len(
        re.findall(
            r"\b("
            r"led|built|created|improved|managed|"
            r"designed|developed|reduced|increased|"
            r"delivered|implemented|launched"
            r")\b",
            text,
        )
    )

    metrics = len(
        re.findall(
            r"\b\d+(?:%|\+|x)?\b",
            text,
        )
    )

    present = [
        name
        for name, found in sections.items()
        if found
    ]

    missing = [
        name
        for name, found in sections.items()
        if not found
    ]

    result = [
        "### Resume overview",
        (
            "Detected sections: "
            f"{', '.join(present) or 'No standard sections detected'}."
        ),
        (
            f"Action-oriented verbs: {action_words}. "
            f"Numeric details: {metrics}."
        ),
        "",
        "### Priority improvements",
    ]

    if missing:
        result.append(
            "- Add or clearly label these sections: "
            f"{', '.join(missing)}."
        )

    if metrics < 3:
        result.append(
            "- Add measurable outcomes such as percentages, "
            "scale, time saved, revenue, ranking, or number of users."
        )

    if action_words < 4:
        result.append(
            "- Rewrite bullets to begin with strong action verbs "
            "and explain the result."
        )

    result.extend(
        [
            "- Tailor the summary, skills, and first experience "
            "bullets to the target job description.",
            "- Replace generic responsibilities with specific "
            "accomplishments and technical evidence.",
        ]
    )

    return "\n".join(result)


def local_pdf_analysis(
    full_text: str,
    vector_db: VectorDatabase,
) -> str:
    """Generate a basic PDF analysis without Groq."""
    results = vector_db.search(
        (
            "document purpose topic summary key points "
            "conclusions findings"
        ),
        top_k=8,
    )

    points = _sentences(results)[:6]

    if not points:
        return (
            "There is not enough selectable text "
            "to analyze this PDF."
        )

    return "\n".join(
        [
            "### Document overview",
            (
                f"The document contains {len(full_text.split())} "
                "extracted words."
            ),
            "",
            "### Key points found",
            *[
                f"- {sentence} *(Page {page})*"
                for sentence, page in points
            ],
        ]
    )