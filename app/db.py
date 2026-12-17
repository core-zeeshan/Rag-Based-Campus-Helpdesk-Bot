import json
import sqlite3
from contextlib import contextmanager
from .config import DB_PATH


@contextmanager
def conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    finally:
        c.close()


def init_db():
    with conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents(
                filename TEXT PRIMARY KEY,
                pages INTEGER NOT NULL,
                chunks INTEGER NOT NULL,
                added_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT DEFAULT '[]',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id);
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
            """
        )


def save_document(filename, pages, chunks):
    with conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO documents(filename,pages,chunks) VALUES(?,?,?)",
            (filename, pages, chunks),
        )


def remove_document(filename):
    with conn() as c:
        c.execute("DELETE FROM documents WHERE filename=?", (filename,))


def list_documents():
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM documents ORDER BY filename")]


def has_document(filename):
    with conn() as c:
        return c.execute("SELECT 1 FROM documents WHERE filename=?", (filename,)).fetchone() is not None


def add_message(session_id, role, content, sources=None):
    with conn() as c:
        c.execute(
            "INSERT INTO messages(session_id,role,content,sources) VALUES(?,?,?,?)",
            (session_id, role, content, json.dumps(sources or [])),
        )


def get_messages(session_id, limit=50):
    with conn() as c:
        rows = c.execute(
            "SELECT role,content,sources FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [
        {"role": r["role"], "content": r["content"], "sources": json.loads(r["sources"])}
        for r in reversed(rows)
    ]


def clear_messages(session_id):
    with conn() as c:
        c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))


def get_meta(key):
    with conn() as c:
        r = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return r["value"] if r else None


def set_meta(key, value):
    with conn() as c:
        c.execute("INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)", (key, value))


def clear_documents():
    with conn() as c:
        c.execute("DELETE FROM documents")
