# Jamia Hamdard Campus Helpdesk Bot

A RAG (Retrieval-Augmented Generation) chatbot that answers student questions using only the
official university documents you give it, and shows the document, page and passage behind every answer.

Developed by Zeeshan Anwar, Enrollment No. 2024-208-013, Jamia Hamdard University.

## Run on Windows
1. Install Python 3.11 (python.org, tick "Add python.exe to PATH").
2. Double-click **setup.bat** (first time only). Then put your free Groq key in the **.env** file
   (key from https://console.groq.com/keys, line `GROQ_API_KEY=...`).
3. Put the university PDFs in the **documents** folder (or upload them in the app: Admin tools).
4. Double-click **run.bat**. The app opens at http://localhost:8000.

## Add the official logo
Save the Jamia Hamdard logo as **static/logo.png** (exact name, PNG with any background). Refresh the page.

## Check accuracy
Double-click **test.bat**. It builds a temporary index from a fictional sample handbook and checks that
the right passage is found for 12 questions and that 3 unrelated questions return nothing.
If your Groq key is set it also checks real answers (correct values, follow-ups, honest "not found").

## How the pipeline works (for the viva)
1. **Extraction** (`app/rag.py`): PyMuPDF reads each page; tables are read row by row and every row keeps its
   column names ("Programme: MBA; Annual Tuition Fee: ..."); repeated headers/footers are removed.
2. **Chunking**: text is packed into ~1100-character passages at paragraph boundaries with 200 characters of
   overlap. Each passage is tagged with document name, page and section heading.
3. **Indexing**: passages go into ChromaDB (meaning search, local MiniLM embeddings) and a BM25 keyword index.
4. **Retrieval**: a question is searched both ways; results are merged with Reciprocal Rank Fusion.
   A relevance gate drops weak matches, so unrelated questions never reach the AI.
5. **Follow-ups**: a small model rewrites "and for B.Pharm?" into a full standalone question first.
6. **Answering**: Llama 3.3 (Groq) must use only the numbered passages, cite them as [1], [2], and reply
   NOT_FOUND when the passages don't contain the answer. Only cited passages are shown as sources.

## Tuning
Admin-only debug view: `/api/debug/retrieve?q=your question` (send header `X-Admin-Password`) shows the passages,
similarity and keyword coverage. Thresholds are in `app/config.py` (DENSE_STRONG, DENSE_WEAK, COV_WEAK, COV_STRONG).

## Files
app/main.py (API), app/rag.py (pipeline), app/db.py (SQLite), app/config.py (settings), static/index.html (UI),
tests/eval_rag.py (accuracy test), Dockerfile (deployment).

## Problems
- "AI key missing" badge: key not saved in `.env`, or app not restarted.
- "free AI limit was reached": Groq free tier is rate limited; wait a minute.
- Scanned PDFs (photos of pages) have no text and are rejected; use a text-based PDF.
