"""Accuracy test for the Campus Helpdesk RAG pipeline.

Run from the project folder (after setup.bat):
    venv\Scripts\python tests\eval_rag.py            (retrieval test + answer test if a Groq key is set)
    venv\Scripts\python tests\eval_rag.py --no-llm   (retrieval test only, uses no API calls)

It builds a throw-away index from a FICTIONAL 'Sample University' handbook (tests/fixtures),
so it never touches your real documents or chat history.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
tmp = Path(tempfile.mkdtemp(prefix="hd_eval_"))
os.environ["HD_DATA_DIR"] = str(tmp / "data")
os.environ["HD_DOCS_DIR"] = str(tmp / "docs")
(tmp / "docs").mkdir(parents=True)
shutil.copy(ROOT / "tests" / "fixtures" / "Sample_University_Handbook.pdf", tmp / "docs")

from app import config, db, rag  # noqa: E402

# (question, text that MUST appear in the retrieved passages)
RETRIEVAL = [
    ("What is the minimum attendance required to appear in exams?", "75 percent"),
    ("Can I sit in the exam with 70% attendance?", "medical certificate"),
    ("What is the fee for re-evaluation?", "Rs. 500 per paper"),
    ("How many days do I have to apply for revaluation after results?", "15 days"),
    ("What is the tuition fee for B.Sc Nursing?", "Programme: B.Sc Nursing"),
    ("How much is the annual fee of MBA?", "Programme: MBA"),
    ("What time does the girls hostel gate close?", "9:30 PM"),
    ("hostel ka gate kitne baje band hota hai", "9:30 PM"),
    ("monthly rent for double sharing room", "Double sharing"),
    ("How many books can a postgraduate student borrow?", "5 books"),
    ("What is the anti-ragging helpline number?", "1800-180-5522"),
    ("What percentage is needed for merit scholarship?", "85 percent"),
]
# questions whose answer is NOT in the documents: retrieval must return nothing
NOT_IN_DOCS = [
    "Who is the prime minister of India?",
    "What is the capital of France?",
    "What is the cricket team selection schedule?",
]
# (history, question, text that must be in the answer or None meaning 'must say not found')
ANSWERS = [
    ([], "What is the minimum attendance to sit in exams?", "75"),
    ([], "What is the tuition fee for B.Sc Nursing?", "62,500"),
    ([], "How many days do I have to apply for re-evaluation and what does it cost?", "15"),
    ([], "What are the hostel fees for MBA students?", None),
    ([], "Who is the vice chancellor of the university?", None),
    ([{"role": "user", "content": "What is the tuition fee for MBA?"},
      {"role": "assistant", "content": "The annual tuition fee for MBA is Rs. 1,20,000 [1]."}],
     "and for B.Pharm?", "85,000"),
]

passed = failed = 0


def check(ok, label):
    global passed, failed
    passed += ok
    failed += (not ok)
    print(("  PASS  " if ok else "  FAIL  ") + label)


db.init_db()
rag.startup_sync()
print(f"Indexed {rag._collection.count()} passages from the sample handbook\n")

print("RETRIEVAL: is the right passage found?")
for q, must in RETRIEVAL:
    hits = rag.retrieve(q)
    check(any(must.lower() in h["text"].lower() for h in hits), f"{q}  ->  '{must}'")

print("\nGROUNDING: unrelated questions must return no passages")
for q in NOT_IN_DOCS:
    hits = rag.retrieve(q)
    check(not hits, f"{q}  ->  {len(hits)} passages")

if "--no-llm" not in sys.argv and config.GROQ_API_KEY and config.GROQ_API_KEY != "paste_your_key_here":
    print("\nANSWERS (uses your Groq key): correct, grounded, honest about missing info")
    for hist, q, must in ANSWERS:
        r = rag.answer(q, hist)
        if must is None:
            check(not r["found"], f"{q}  ->  should say 'not found'  (got: {r['answer'][:70]!r})")
        else:
            check(r["found"] and must in r["answer"] and bool(r["sources"]), f"{q}  ->  contains '{must}' with sources")
else:
    print("\n(Answer tests skipped: no Groq key set or --no-llm used)")

print(f"\nResult: {passed} passed, {failed} failed")
shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if failed else 0)
