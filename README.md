# ResumeLens — RAG-Powered Resume & PDF Analyzer

ResumeLens is a Retrieval-Augmented Generation application built with Streamlit. It analyzes resumes and general PDF documents, answers questions using document evidence, and provides page-aware responses.

## Features

- Separate **Analyze Resume** and **Analyze PDF** modes
- PDF text extraction with page tracking
- Overlapping document chunking
- Persistent Chroma vector database
- TF-IDF-based document retrieval
- Groq-powered grounded answers
- Resume section and ATS-oriented feedback
- General PDF summaries and key-point extraction
- Important names, dates, numbers, conclusions, and action items
- Local fallback analysis when Groq is unavailable
- Optional `.env` configuration
- Streamlit Secrets support
- In-app Groq API-key input

## Technologies Used

- Python
- Streamlit
- PyPDF
- Scikit-learn
- Groq API
- ChromaDB
- TF-IDF Vectorization
- Joblib
- NumPy
- Python-dotenv

## Project Structure

```text
ResumeLens/
│
├── app.py
├── streamlit_app.py
├── config.py
├── ingestion.py
├── vector_store.py
├── analysis.py
├── requirements.txt
├── .env
├── .env.example
├── README.md
│
└── data/
    └── chroma_db/