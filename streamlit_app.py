"""Pipeline stage 4: Streamlit user interface."""

from __future__ import annotations

import hashlib
import os

import streamlit as st

from analysis import (
    answer_question,
    groq_completion,
    local_pdf_analysis,
    resume_fallback,
)
from config import VECTOR_DB_DIR
from ingestion import (
    create_chunks,
    extract_pages,
    full_text,
)
from vector_store import (
    VectorDatabase,
    format_context,
)


def main() -> None:
    st.set_page_config(
        page_title="ResumeLens",
        page_icon="📄",
        layout="wide",
    )

    st.title("📄 ResumeLens")
    st.caption(
        "Groq-powered RAG resume and PDF analyzer"
    )

    with st.sidebar:
        st.header("Settings")

        mode = st.radio(
            "Choose an analysis mode",
            [
                "Analyze Resume",
                "Analyze PDF",
            ],
        )

        manual_api_key = st.text_input(
            "Groq API key (optional)",
            type="password",
            help="Used only for this running session.",
        )

        active_api_key = (
            manual_api_key
            or os.getenv("GROQ_API_KEY")
        )

        if active_api_key:
            st.success(
                "Groq generation is enabled"
            )
        else:
            st.info(
                "Local mode is ready. Add GROQ_API_KEY "
                "to .env or enter it above for richer answers."
            )

        st.markdown(
            "**Pipeline**\n\n"
            "1. Ingest PDF\n"
            "2. Create chunks\n"
            "3. Store vectors in Chroma\n"
            "4. Retrieve relevant context\n"
            "5. Generate with Groq"
        )

    uploaded_file = st.file_uploader(
        "Upload a resume or PDF",
        type=["pdf"],
    )

    if not uploaded_file:
        st.info(
            "Upload a PDF to begin."
        )
        return

    pdf_bytes = uploaded_file.getvalue()

    document_hash = hashlib.sha256(
        pdf_bytes
    ).hexdigest()

    vector_db = VectorDatabase(
        VECTOR_DB_DIR
    )

    if (
        st.session_state.get(
            "document_hash"
        )
        != document_hash
    ):
        try:
            with st.spinner(
                "Ingesting PDF and building vector database..."
            ):
                pages = extract_pages(
                    pdf_bytes
                )

                chunks = create_chunks(
                    pages
                )

                vector_db.rebuild(
                    chunks
                )

            if not any(
                page.strip()
                for page in pages
            ):
                st.warning(
                    "No selectable text was found. "
                    "Scanned PDF OCR is not supported yet."
                )
                return

            st.session_state.document_hash = (
                document_hash
            )

            st.session_state.pages = pages
            st.session_state.chunks = chunks
            st.session_state.full_text = (
                full_text(pages)
            )

        except Exception as exc:
            st.error(
                f"Pipeline error: {exc}"
            )
            return

    pages = st.session_state.pages
    document_text = st.session_state.full_text

    st.success(
        f"Indexed {len(pages)} page(s) into "
        f"{len(st.session_state.chunks)} chunks in Chroma."
    )

    analysis_tab, ask_tab, text_tab = st.tabs(
        [
            "Analysis",
            "Ask the document",
            "Extracted text",
        ]
    )

    with analysis_tab:
        st.subheader(mode)

        button_label = (
            "Analyze resume"
            if mode == "Analyze Resume"
            else "Analyze PDF"
        )

        if st.button(
            button_label,
            type="primary",
        ):
            with st.spinner(
                "Retrieving context and analyzing document..."
            ):
                if mode == "Analyze Resume":
                    results = vector_db.search(
                        (
                            "resume summary experience education "
                            "skills projects achievements measurable "
                            "impact"
                        ),
                        top_k=8,
                    )

                    generated = groq_completion(
                        (
                            "Analyze this resume. Return concise "
                            "sections for: profile summary, strongest "
                            "skills with evidence, experience and "
                            "project impact, missing or weak areas, "
                            "three prioritized improvements, and ATS "
                            "keyword advice. Cite page numbers and do "
                            "not invent information."
                        ),
                        format_context(
                            results
                        ),
                        api_key=active_api_key,
                    )

                    if (
                        generated
                        and not generated.startswith(
                            "GROQ_ERROR:"
                        )
                    ):
                        st.markdown(
                            generated
                        )

                    else:
                        if (
                            generated
                            and generated.startswith(
                                "GROQ_ERROR:"
                            )
                        ):
                            st.error(
                                generated.replace(
                                    "GROQ_ERROR:",
                                    "Groq API error:",
                                    1,
                                )
                            )

                            st.warning(
                                "Groq could not generate the analysis, "
                                "so local resume analysis was used."
                            )

                        st.markdown(
                            resume_fallback(
                                document_text
                            )
                        )

                else:
                    results = vector_db.search(
                        (
                            "document purpose topic summary key "
                            "points findings conclusion important details"
                        ),
                        top_k=8,
                    )

                    generated = groq_completion(
                        (
                            "Analyze this PDF as a general document. "
                            "Return: document purpose, a concise "
                            "summary, five key points, important "
                            "names/dates/numbers, and any conclusions "
                            "or action items. Cite page numbers and "
                            "say when something is not stated."
                        ),
                        format_context(
                            results
                        ),
                        api_key=active_api_key,
                    )

                    if (
                        generated
                        and not generated.startswith(
                            "GROQ_ERROR:"
                        )
                    ):
                        st.markdown(
                            generated
                        )

                    else:
                        if (
                            generated
                            and generated.startswith(
                                "GROQ_ERROR:"
                            )
                        ):
                            st.error(
                                generated.replace(
                                    "GROQ_ERROR:",
                                    "Groq API error:",
                                    1,
                                )
                            )

                            st.warning(
                                "Groq could not generate the analysis, "
                                "so local PDF analysis was used."
                            )

                        st.markdown(
                            local_pdf_analysis(
                                document_text,
                                vector_db,
                            )
                        )

    with ask_tab:
        st.subheader(
            "Ask the document"
        )

        question = st.text_input(
            "Ask a question about the uploaded file",
            placeholder=(
                "Example: What projects and technologies are mentioned?"
            ),
        )

        if question:
            with st.spinner(
                "Retrieving relevant context..."
            ):
                answer, error = answer_question(
                    question,
                    vector_db,
                    api_key=active_api_key,
                )

                if error:
                    st.error(
                        error.replace(
                            "GROQ_ERROR:",
                            "Groq API error:",
                            1,
                        )
                    )

                    st.warning(
                        "Groq could not generate the response, "
                        "so local retrieval was used."
                    )

                st.markdown(
                    answer
                )

    with text_tab:
        st.subheader(
            "Extracted text"
        )

        for page_number, page_text in enumerate(
            pages,
            start=1,
        ):
            with st.expander(
                f"Page {page_number}"
            ):
                st.write(
                    page_text
                    or "(No selectable text on this page)"
                )


if __name__ == "__main__":
    main()