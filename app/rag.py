
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import chromadb
from chromadb.config import Settings
from groq import Groq

from . import config, db

_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
_collection = _client.get_or_create_collection("campus_docs_v2", metadata={"hnsw:space": "cosine"})

CITE_RE = re.compile(r"\[\d+\]")
NOT_FOUND_MSG = (
    "I couldn't find this in the official documents I have. "
    "Please contact the concerned university office to confirm."
)
GREETING_MSG = (
    "Hello! I'm the Jamia Hamdard Campus Helpdesk. Ask me about admissions, fees, exams, "
    "attendance, hostel or other university policies, and I'll answer from the official documents."
)
GREETING_RE = re.compile(
    r"^\s*(hi+|hello+|hey+|salam|assalam\w*|namaste|good\s+(morning|afternoon|evening)|"
    r"thanks?(\s+you)?|thank\s+you|ok(ay)?|bye)\W*$", re.I)

SYSTEM_PROMPT = """You are the Campus Helpdesk assistant for Jamia Hamdard University. You answer students' questions strictly from the numbered CONTEXT passages supplied with each question. The passages come from official university documents.

Rules:
1. Use only facts stated in CONTEXT. Never use outside knowledge, never guess, never fill gaps.
2. If CONTEXT does not contain the information needed to answer, reply with exactly: NOT_FOUND
3. If CONTEXT answers only part of the question, answer that part and say clearly which part the documents do not cover.
4. Copy numbers, dates, fees, percentages, eligibility conditions and names exactly as written. Never round, convert or infer. If passages disagree, mention both and cite each.
5. Table rows appear as "Column: value; Column: value". Read the column names to choose the right value and do not mix values from different rows.
6. After every sentence or bullet that uses a passage, add its number in square brackets, like [1] or [2][3]. Cite only passages you actually used.
7. Be concise and direct: give the answer first, then short bullets for conditions or steps. No tables, no headings, no phrases like "according to the context".
8. Reply in the language the student used (English or Hinglish)."""

REWRITE_PROMPT = (
    "Rewrite the student's last message as ONE standalone question that can be understood without the "
    "conversation. Resolve pronouns and omitted subjects using the conversation. Keep the original meaning. "
    "Do not answer it and do not add facts. If it is already standalone, return it unchanged. "
    "Output only the question."
)

# ---------------------------------------------------------------- text helpers
STOP = set("""a an the and or of to in on at for from by with about as is are was were be been being am do does did
what which who whom whose when where why how can could should would will shall may might must i me my we our you your
it its this that these those there their they them he she his her if then than so not no yes any some all each per
please tell give need want know get have has had also into out up over under after before during between within
ka ki ke ko se me mein hai hain kya kaise kitna kitne kitni kab kahan aur ya hota hoti hote tha thi baje band
""".split())


def stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("sses"):
        return t[:-2]
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


# common university vocabulary variants -> one canonical word (applied to documents AND questions)
ALIAS = {"percentage": "percent", "revaluation": "reevaluation", "exam": "examination", "installment": "instalment",
         "pg": "postgraduate", "ug": "undergraduate", "fees": "fee", "timing": "time", "timings": "time",
         "reexamination": "reevaluation", "hostler": "hostel", "hostelite": "hostel"}


def tokenize(s: str):
    out = []
    s = s.lower().replace("%", " percent ")
    s = re.sub(r"\bre-(?=[a-z])", "re", s)  # re-evaluation -> reevaluation
    for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", s):
        st = ALIAS.get(stem(t), ALIAS.get(t, stem(t)))
        if t in STOP or st in STOP:
            continue
        if len(st) > 1 or st.isdigit():
            out.append(st)
    return out


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = [len(t) for t in docs_tokens]
        self.N = len(docs_tokens)
        self.avg = (sum(self.len) / self.N) if self.N else 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def score(self, qtokens):
        scores = [0.0] * self.N
        for q in set(qtokens):
            idf = self.idf.get(q)
            if not idf:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(q)
                if f:
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return scores


# keyword index held in memory, rebuilt whenever documents change
_lex = {"ids": [], "docs": [], "metas": [], "tokens": [], "bm25": None, "pos": {}}


def rebuild_lexical():
    data = _collection.get(include=["documents", "metadatas"])
    _lex["ids"], _lex["docs"], _lex["metas"] = data["ids"], data["documents"], data["metadatas"]
    _lex["tokens"] = [tokenize(d) for d in _lex["docs"]]
    _lex["bm25"] = BM25(_lex["tokens"])
    _lex["pos"] = {cid: i for i, cid in enumerate(_lex["ids"])}


# ---------------------------------------------------------------- reading documents
BULLET = re.compile(r"^\s*(?:[•●▪◦■□\-–—*]|\(?\d{1,2}[.)]|\(?[a-z][.)]|\([ivx]+\))\s+")


def _block_units(txt: str):
    """Turn one text block into units: wrapped lines are joined, bullets stay separate."""
    units = []
    for line in txt.replace("\u00ad", "").split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if not line:
            continue
        if not units or BULLET.match(line):
            units.append(line)
        elif units[-1].endswith("-") and line[:1].islower():
            units[-1] = units[-1][:-1] + line
        else:
            units[-1] += " " + line
    return units


def _table_units(rows):
    """Each table row becomes 'Header: value; Header: value' so it makes sense on its own."""
    rows = [[re.sub(r"\s+", " ", (c or "")).strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    header = rows[0]
    usable = len(rows) > 1 and sum(1 for h in header if h) >= max(2, len(header) // 2)
    if not usable:
        return [" | ".join(c for c in r if c) for r in rows]
    out = [" | ".join(h for h in header if h)]
    for r in rows[1:]:
        cells = [f"{h}: {c}" if h else c for h, c in zip(header, r) if c]
        if cells:
            out.append("; ".join(cells))
    return out


def _pdf_pages(path: Path):
    import fitz  # PyMuPDF
    pages = []
    with fitz.open(str(path)) as doc:
        for pno, page in enumerate(doc, start=1):
            try:
                tables = page.find_tables().tables
            except Exception:
                tables = []
            rects = [fitz.Rect(t.bbox) for t in tables]
            items = []
            for b in page.get_text("blocks", sort=True):
                if b[6] != 0:  # skip images
                    continue
                r = fitz.Rect(b[:4])
                area = r.get_area()
                if area > 0 and any((r & tr).get_area() > 0.5 * area for tr in rects):
                    continue  # this text is inside a table, handled below
                u = _block_units(b[4])
                if u:
                    items.append((b[1], u))
            for t, r in zip(tables, rects):
                u = _table_units(t.extract())
                if u:
                    items.append((r.y0, u))
            items.sort(key=lambda x: x[0])
            pages.append((pno, [u for _, us in items for u in us]))
    return pages


def _strip_repeated(pages):
    """Remove running headers/footers/page numbers that repeat on many pages."""
    if len(pages) < 4:
        return pages
    norm = lambda u: re.sub(r"\d+", "#", u.lower())
    counts = Counter()
    for _, units in pages:
        counts.update({norm(u) for u in units if len(u) < 120})
    limit = max(3, int(0.4 * len(pages)))
    repeated = {k for k, v in counts.items() if v >= limit}
    return [(p, [u for u in units if norm(u) not in repeated]) for p, units in pages]


def extract_pages(path: Path):
    """Returns [(page_number, [text units])]."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            pages = _pdf_pages(path)
        except Exception as e:
            print(f"[warn] PyMuPDF failed on {path.name} ({e}); using fallback reader")
            from pypdf import PdfReader
            pages = [(i + 1, _block_units(p.extract_text() or "")) for i, p in enumerate(PdfReader(str(path)).pages)]
        return _strip_repeated(pages)
    text = path.read_text(encoding="utf-8", errors="ignore")
    units = []
    for para in re.split(r"\n\s*\n", text):
        units.extend(_block_units(para))
    return [(1, units)]


# ---------------------------------------------------------------- chunking
CONNECT = {"of", "and", "for", "the", "in", "to", "on", "&", "at", "with"}


def is_heading(u: str) -> bool:
    words = u.split()
    if not 1 <= len(words) <= 10 or len(u) > 90 or u.endswith((".", ",", ";")):
        return False
    if re.match(r"^(\d+(\.\d+)*[.)]?|[IVX]+[.)])\s+[A-Za-z]", u) and len(words) <= 10:
        return True
    if BULLET.match(u) or ":" in u or any(ch.isdigit() for ch in u):
        return False
    if u.isupper() and len(words) <= 10:
        return True
    caps = [w for w in words if w.lower() not in CONNECT]
    return len(words) >= 2 and all(w[:1].isupper() for w in caps) and len(words) <= 7


def _split_long(u: str):
    if len(u) <= config.CHUNK_SIZE * 1.3:
        return [u]
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", u):
        if cur and len(cur) + len(s) > config.CHUNK_SIZE:
            out.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return out


def chunk_units(units, section):
    """Greedy packing of units into ~CHUNK_SIZE chunks with overlap.
    Returns ([(text, section_at_start)], last_section)."""
    out, buf, size, start_sec = [], [], 0, section
    for u in units:
        if is_heading(u):
            section = u
        for piece in _split_long(u):
            if buf and size + len(piece) > config.CHUNK_SIZE:
                carry = []
                if len(buf) > 1 and is_heading(buf[-1]):  # never end a chunk on a lone heading
                    carry = [buf.pop()]
                out.append(("\n".join(buf), start_sec))
                keep, k = [], 0
                for x in reversed(buf):
                    if k + len(x) > config.CHUNK_OVERLAP:
                        break
                    keep.insert(0, x)
                    k += len(x)
                buf = keep + carry
                size = sum(len(x) + 1 for x in buf)
                start_sec = section
            if not buf:
                start_sec = section
            buf.append(piece)
            size += len(piece) + 1
    if buf:
        out.append(("\n".join(buf), start_sec))
    return out, section


def _title(filename: str) -> str:
    return re.sub(r"[_\-]+", " ", Path(filename).stem).strip()


# ---------------------------------------------------------------- indexing
def delete_document(filename: str):
    _collection.delete(where={"source": filename})
    db.remove_document(filename)
    rebuild_lexical()


def ingest_file(path: Path, rebuild=True):
    """Index one file. Re-uploading the same filename replaces the old version."""
    filename = path.name
    title = _title(filename)
    pages = extract_pages(path)
    ids, docs, metas, section = [], [], [], ""
    for page_no, units in pages:
        chunks, section = chunk_units(units, section)
        for i, (text, sec) in enumerate(chunks):
            if len(text.strip()) < 15:
                continue
            head = f"{title} | page {page_no}" + (f" | {sec}" if sec else "")
            ids.append(f"{filename}::p{page_no}::c{i}")
            docs.append(f"{head}\n{text}")
            metas.append({"source": filename, "page": page_no, "section": sec[:120]})
    if not docs:
        raise ValueError(
            "No readable text found. If this is a scanned PDF (photos of pages), it needs OCR first."
        )
    _collection.delete(where={"source": filename})
    for s in range(0, len(ids), 100):
        _collection.add(ids=ids[s:s + 100], documents=docs[s:s + 100], metadatas=metas[s:s + 100])
    db.save_document(filename, len(pages), len(docs))
    if rebuild:
        rebuild_lexical()
    return {"filename": filename, "pages": len(pages), "chunks": len(docs)}


def _wipe_collection():
    ids = _collection.get()["ids"]
    for s in range(0, len(ids), 500):
        _collection.delete(ids=ids[s:s + 500])


def startup_sync():
    """Runs at startup. Rebuilds the whole index if the pipeline version changed,
    and indexes any file in /documents that is not indexed yet."""
    if db.get_meta("index_version") != config.INDEX_VERSION:
        print("[index] pipeline updated - re-indexing all documents")
        try:
            _client.delete_collection("campus_docs")  # leftover from the first version
        except Exception:
            pass
        _wipe_collection()
        db.clear_documents()
    added = []
    for p in sorted(config.DOCS_DIR.iterdir()):
        if p.suffix.lower() in config.ALLOWED_EXT and not db.has_document(p.name):
            try:
                added.append(ingest_file(p, rebuild=False))
            except Exception as e:
                print(f"[skip] {p.name}: {e}")
    db.set_meta("index_version", config.INDEX_VERSION)
    rebuild_lexical()
    return added


# ---------------------------------------------------------------- retrieval
def _coverage(qset, tokset):
    """Share of the question's keywords found in a passage, weighted by rarity.
    Keywords that appear in no document at all count fully against the passage."""
    bm = _lex["bm25"]
    unknown = math.log(1 + (bm.N + 0.5) / 0.5)
    # a number that appears in no document (e.g. "70" in "my attendance is 70%") is the student's own
    # situation, not evidence the question is off-topic, so it is ignored
    qset = {t for t in qset if t in bm.idf or not t.isdigit()}
    total = sum(bm.idf.get(t, unknown) for t in qset)
    got = sum(bm.idf.get(t, unknown) for t in qset if t in tokset)
    return got / total if total else 0.0


def _relevant(sim, cov):
    """Strong meaning match alone, OR a medium meaning match backed by keywords, OR strong keyword match."""
    return (sim >= config.DENSE_STRONG
            or (sim >= config.DENSE_WEAK and cov >= config.COV_WEAK)
            or cov >= config.COV_STRONG)


def retrieve(query: str, k: int = None):
    """Hybrid search: meaning (vector) + keywords (BM25), fused with Reciprocal Rank Fusion,
    then filtered so irrelevant passages are dropped instead of being sent to the AI."""
    k = k or config.TOP_K
    n = _collection.count()
    if n == 0 or not _lex["ids"]:
        return []
    qt = tokenize(query)
    qset = set(qt)

    res = _collection.query(query_texts=[query], n_results=min(n, 400))
    dense = {cid: 1 - dist for cid, dist in zip(res["ids"][0], res["distances"][0])}
    dense_rank = res["ids"][0][:config.CANDIDATES]

    lex_rank = []
    if qt:
        sc = _lex["bm25"].score(qt)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:config.CANDIDATES]
        lex_rank = [_lex["ids"][i] for i in order if sc[i] > 0]

    fused = defaultdict(float)
    for r, cid in enumerate(dense_rank):
        fused[cid] += 1 / (60 + r)
    for r, cid in enumerate(lex_rank):
        fused[cid] += 1 / (60 + r)

    hits = []
    for cid in sorted(fused, key=lambda c: -fused[c]):
        i = _lex["pos"][cid]
        coverage = _coverage(qset, set(_lex["tokens"][i])) if qset else 0.0
        sim = dense.get(cid, 0.0)
        if not _relevant(sim, coverage):
            continue  # not relevant enough: never sent to the AI
        head, _, body = _lex["docs"][i].partition("\n")
        m = _lex["metas"][i]
        hits.append({"id": cid, "text": body, "head": head, "source": m["source"], "page": m["page"],
                     "section": m.get("section", ""), "sim": round(sim, 3),
                     "coverage": round(coverage, 2), "fused": round(fused[cid], 4)})
        if len(hits) >= k:
            break
    return hits


# ---------------------------------------------------------------- answering
def _groq():
    if not config.GROQ_API_KEY or config.GROQ_API_KEY == "paste_your_key_here":
        raise RuntimeError("GROQ_API_KEY is missing. Add it to the .env file and restart the app.")
    return Groq(api_key=config.GROQ_API_KEY)


def rewrite_question(question: str, history):
    """Make follow-up questions standalone ('what about PG?' -> full question)."""
    if not history:
        return question
    lines = []
    for m in history[-4:]:
        who = "Student" if m["role"] == "user" else "Assistant"
        lines.append(who + ": " + CITE_RE.sub("", m["content"])[:300])
    convo = "\n".join(lines)
    try:
        r = _groq().chat.completions.create(
            model=config.REWRITE_MODEL, temperature=0, max_tokens=120,
            messages=[{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": f"Conversation:\n{convo}\n\nLast message: {question}"}],
        )
        out = (r.choices[0].message.content or "").strip().split("\n")[0].strip('" ')
        return out if 3 <= len(out) <= 300 else question
    except Exception:
        return question


def _snippet(hit, limit=380):
    """Readable preview of a passage: no repeated heading, cut at a word boundary."""
    t = hit["text"]
    if hit["section"] and t.startswith(hit["section"]):
        t = t[len(hit["section"]):].lstrip()
    t = re.sub(r"\s*\n\s*", " ", t).strip()
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " …"
    return t


def answer(question: str, history=None):
    if GREETING_RE.match(question):
        _groq()  # still validates the key so setup problems are visible early
        return {"answer": GREETING_MSG, "sources": [], "found": True}
    client = _groq()
    standalone = rewrite_question(question, history)
    hits = retrieve(standalone)
    if not hits and standalone != question:
        hits = retrieve(question)
    if not hits:
        if _collection.count() == 0:
            return {"answer": "No documents have been added yet. Ask the admin to upload the university documents.",
                    "sources": [], "found": False, "query": standalone}
        return {"answer": NOT_FOUND_MSG, "sources": [], "found": False, "query": standalone}

    context = "\n\n".join(
        f"[{i}] Document: {h['source']} | Page: {h['page']}" + (f" | Section: {h['section']}" if h["section"] else "")
        + f"\n{h['text']}" for i, h in enumerate(hits, 1))
    resp = client.chat.completions.create(
        model=config.GROQ_MODEL, temperature=0, max_tokens=800,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {standalone}"}],
    )
    text = (resp.choices[0].message.content or "").strip()
    if text.upper().startswith("NOT_FOUND") or not text:
        return {"answer": NOT_FOUND_MSG, "sources": [], "found": False, "query": standalone}

    cited = []
    for m in re.findall(r"\[(\d{1,2})\]", text):
        n_ = int(m)
        if 1 <= n_ <= len(hits) and n_ not in cited:
            cited.append(n_)
    if not cited:  # model forgot to cite: show the two best passages
        cited = [1, 2][:len(hits)]
    sources = [{"id": n_, "source": hits[n_ - 1]["source"], "page": hits[n_ - 1]["page"],
                "section": hits[n_ - 1]["section"], "snippet": _snippet(hits[n_ - 1])} for n_ in sorted(cited)]
    return {"answer": text, "sources": sources, "found": True, "query": standalone}
