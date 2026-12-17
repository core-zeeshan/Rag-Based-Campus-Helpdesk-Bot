import shutil
import uuid
from pathlib import Path

import groq
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, rag

app = FastAPI(title="Jamia Hamdard Campus Helpdesk Bot")


class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    session_id: str = Field(min_length=4, max_length=64)


def require_admin(password: str | None):
    if password != config.ADMIN_PASSWORD:
        raise HTTPException(401, "Wrong admin password.")


@app.on_event("startup")
def startup():
    db.init_db()
    added = rag.startup_sync()
    for a in added:
        print(f"[indexed] {a['filename']}: {a['pages']} pages, {a['chunks']} chunks")


@app.get("/api/health")
def health():
    docs = db.list_documents()
    return {"ok": True, "api_key_set": bool(config.GROQ_API_KEY) and config.GROQ_API_KEY != "paste_your_key_here",
            "documents": len(docs), "passages": sum(d["chunks"] for d in docs), "model": config.GROQ_MODEL}


@app.post("/api/admin/check")
def admin_check(x_admin_password: str | None = Header(default=None)):
    require_admin(x_admin_password)
    return {"ok": True}


@app.get("/api/debug/retrieve")
def debug_retrieve(q: str, x_admin_password: str | None = Header(default=None)):
    """Shows exactly which passages the search finds for a question (no AI involved)."""
    require_admin(x_admin_password)
    return {"query": q, "tokens": rag.tokenize(q), "hits": rag.retrieve(q)}


@app.post("/api/chat")
def chat(body: ChatIn):
    history = db.get_messages(body.session_id, limit=6)
    try:
        result = rag.answer(body.question.strip(), history)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    except groq.RateLimitError:
        raise HTTPException(429, "The free AI limit was reached. Please wait a minute and ask again.")
    except groq.AuthenticationError:
        raise HTTPException(400, "The Groq API key was rejected. Check GROQ_API_KEY in the .env file.")
    except Exception as e:
        raise HTTPException(502, f"The AI service had a problem: {e}")
    db.add_message(body.session_id, "user", body.question.strip())
    db.add_message(body.session_id, "assistant", result["answer"], result["sources"])
    return result


@app.get("/api/history/{session_id}")
def history(session_id: str):
    return db.get_messages(session_id)


@app.delete("/api/history/{session_id}")
def clear_history(session_id: str):
    db.clear_messages(session_id)
    return {"ok": True}


@app.get("/api/documents")
def documents():
    return db.list_documents()


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), x_admin_password: str | None = Header(default=None)):
    require_admin(x_admin_password)
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in config.ALLOWED_EXT:
        raise HTTPException(400, "Only PDF, TXT or MD files are supported.")
    dest = config.DOCS_DIR / name
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    if dest.stat().st_size > config.MAX_UPLOAD_MB * 1024 * 1024:
        dest.unlink()
        raise HTTPException(400, f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        return rag.ingest_file(dest)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(e))


@app.delete("/api/documents/{filename}")
def delete_document(filename: str, x_admin_password: str | None = Header(default=None)):
    require_admin(x_admin_password)
    name = Path(filename).name
    rag.delete_document(name)
    (config.DOCS_DIR / name).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(config.STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
