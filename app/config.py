import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
# Small fast model used only to turn follow-up questions into standalone questions
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "llama-3.1-8b-instant").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

# HD_DATA_DIR / HD_DOCS_DIR let the test script use a throw-away copy
DATA_DIR = Path(os.getenv("HD_DATA_DIR", BASE_DIR / "data"))
DOCS_DIR = Path(os.getenv("HD_DOCS_DIR", BASE_DIR / "documents"))
STATIC_DIR = BASE_DIR / "static"
DB_PATH = DATA_DIR / "helpdesk.db"
CHROMA_DIR = DATA_DIR / "chroma"

# --- RAG tuning ---
CHUNK_SIZE = 1100        # target characters per chunk
CHUNK_OVERLAP = 200      # characters repeated between neighbouring chunks
TOP_K = 6                # passages sent to the AI
CANDIDATES = 25          # candidates taken from each search method before fusion
# A passage is sent to the AI only if: meaning-similarity >= DENSE_STRONG,
# or similarity >= DENSE_WEAK together with keyword coverage >= COV_WEAK,
# or keyword coverage >= COV_STRONG.  Use /api/debug/retrieve to tune these.
DENSE_STRONG = 0.40
DENSE_WEAK = 0.25
COV_WEAK = 0.30
COV_STRONG = 0.45
INDEX_VERSION = "2"      # bump to force a full re-index of all documents

ALLOWED_EXT = {".pdf", ".txt", ".md"}
MAX_UPLOAD_MB = 25

DATA_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)
