# app/main.py
import io, os, re, json, uuid, hashlib, secrets
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime, timedelta

import fitz  # PyMuPDF
import numpy as np
import requests
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from azure.storage.blob import BlobServiceClient
from openai import AzureOpenAI

# ---------------- Env helpers ----------------
load_dotenv()

def require(name: str) -> str:
    v = os.getenv(name)
    if not v or not v.strip():
        raise RuntimeError(f"Missing required env: {name}")
    return v

def clean(v: str) -> str:
    return v.strip().strip('"').strip("'")

def clip_pad_s() -> float:
    try:
        return float(os.getenv("CLIP_RANGE_PAD_SEC", "6"))
    except Exception:
        return 6.0

# ---------------- Azure Blob helpers ----------------
def _conn_str() -> str:
    return clean(require("AZURE_STORAGE_CONNECTION_STRING"))

def blob_service() -> BlobServiceClient:
    return BlobServiceClient.from_connection_string(_conn_str())

def parse_account_from_conn(conn_str: str) -> Tuple[Optional[str], Optional[str]]:
    cs = clean(conn_str)
    parts = dict(p.split("=", 1) for p in cs.split(";") if "=" in p)
    return parts.get("AccountName"), parts.get("AccountKey")

def blob_url(container: str, blob_path: str) -> str:
    acct, _ = parse_account_from_conn(_conn_str())
    return f"https://{acct}.blob.core.windows.net/{container}/{blob_path}"

# ---------------- Postgres (auto-bootstrap DB) ----------------
def _pg_env():
    return {
        "dbname": os.getenv("POSTGRES_DB", "edutech"),
        "user": require("POSTGRES_USER"),
        "password": require("POSTGRES_PASSWORD"),
        "host": require("POSTGRES_HOST"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "bootstrap_db": os.getenv("POSTGRES_BOOTSTRAP_DB", "postgres"),
    }

def _connect(dbname: str):
    cfg = _pg_env()
    return psycopg.connect(
        dbname=dbname,
        user=cfg["user"],
        password=cfg["password"],
        host=cfg["host"],
        port=cfg["port"],
        row_factory=dict_row,
        autocommit=True,
    )

def ensure_database_exists():
    cfg = _pg_env()
    target = cfg["dbname"]
    try:
        with _connect(target):
            return
    except Exception:
        pass
    with _connect(cfg["bootstrap_db"]) as conn, conn.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_database WHERE datname=%s", (target,))
        if not cur.fetchone():
            cur.execute(f'CREATE DATABASE "{target}"')

def pg_conn():
    ensure_database_exists()
    return _connect(_pg_env()["dbname"])

# ---------------- Schema & seed ----------------
def ensure_schema():
    """Create/repair all tables, FKs, UNIQUEs, indexes."""
    with pg_conn() as conn, conn.cursor() as cur:
        # Core auth
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                is_active BOOLEAN DEFAULT TRUE
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_sessions (
                session_token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                last_accessed TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Courses & enrollments
        cur.execute("""
            CREATE TABLE IF NOT EXISTS courses (
                course_id TEXT PRIMARY KEY,
                course_name TEXT UNIQUE NOT NULL,
                description TEXT,
                blob_folder TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                is_active BOOLEAN DEFAULT TRUE
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS user_courses (
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                course_id TEXT NOT NULL REFERENCES courses(course_id) ON DELETE CASCADE,
                enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, course_id)
            )
        """)
        # Content tables
        cur.execute("""CREATE TABLE IF NOT EXISTS document (doc_id TEXT PRIMARY KEY)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS lesson (lesson_id TEXT PRIMARY KEY)""")
        cur.execute("""CREATE TABLE IF NOT EXISTS text_chunk (chunk_id TEXT PRIMARY KEY)""")

        # Document columns
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS course_id TEXT""")
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS title TEXT""")
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS source_pdf_uri TEXT""")
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS blob_path TEXT""")
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS filename TEXT""")   # <- unique key
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS upload_method TEXT DEFAULT 'blob'""")
        cur.execute("""ALTER TABLE document ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP""")

        # Lesson columns
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS course_id TEXT""")
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS title TEXT""")
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS source_video_uri TEXT""")
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS blob_path TEXT""")
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS filename TEXT""")     # <- unique key
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS upload_method TEXT DEFAULT 'blob'""")
        cur.execute("""ALTER TABLE lesson ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP""")

        # Text chunk columns
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS doc_id TEXT""")
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS lesson_id TEXT""")
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS page_no INTEGER""")
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS ts_start_ms INTEGER""")
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS ts_end_ms INTEGER""")
        cur.execute("""ALTER TABLE text_chunk ADD COLUMN IF NOT EXISTS text TEXT""")

        # Embedding column (double precision[])
        cur.execute("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name='text_chunk' AND column_name='embedding'
                ) THEN
                    ALTER TABLE text_chunk ADD COLUMN embedding double precision[];
                END IF;
            END$$;
        """)

        # FKs
        cur.execute("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.table_constraints 
                    WHERE constraint_name = 'fk_document_course'
                ) THEN
                    ALTER TABLE document ADD CONSTRAINT fk_document_course 
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE;
                END IF;
            END$$;
        """)
        cur.execute("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.table_constraints 
                    WHERE constraint_name = 'fk_lesson_course'
                ) THEN
                    ALTER TABLE lesson ADD CONSTRAINT fk_lesson_course 
                    FOREIGN KEY (course_id) REFERENCES courses(course_id) ON DELETE CASCADE;
                END IF;
            END$$;
        """)

        # UNIQUE by filename (global)
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS uq_document_filename ON document((lower(filename)))""")
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS uq_lesson_filename   ON lesson((lower(filename)))""")

        # Useful indexes
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_text_chunk_doc ON text_chunk(doc_id)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_text_chunk_lesson ON text_chunk(lesson_id)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_text_chunk_page ON text_chunk(page_no)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_document_course ON document(course_id)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_lesson_course ON lesson(course_id)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_user_sessions_token ON user_sessions(session_token)""")
        cur.execute("""CREATE INDEX IF NOT EXISTS ix_user_sessions_expires ON user_sessions(expires_at)""")

def init_default_courses():
    """Seed defaults that match your blob top-level folders."""
    defaults = [
        {"course_id": "course-1", "course_name": "Cloud", "description": "Cloud fundamentals & architecture",
         "blob_folder": "Course-1(Cloud)"},
        {"course_id": "course-2", "course_name": "Devops", "description": "DevOps practices & tooling",
         "blob_folder": "Course-2(Devops)"},
        {"course_id": "course-3", "course_name": "Machine Learning", "description": "Intro to ML concepts & workflows",
         "blob_folder": "Course-3(Machine Learning)"},
    ]
    with pg_conn() as conn, conn.cursor() as cur:
        for c in defaults:
            cur.execute("""
                INSERT INTO courses (course_id, course_name, description, blob_folder)
                VALUES (%s,%s,%s,%s)
                ON CONFLICT (course_id) DO UPDATE
                SET course_name=EXCLUDED.course_name,
                    description=EXCLUDED.description,
                    blob_folder=EXCLUDED.blob_folder
            """, (c["course_id"], c["course_name"], c["description"], c["blob_folder"]))

# ---- Bootstrap once, WITHOUT FastAPI startup hook ----
_BOOTSTRAPPED = False
def bootstrap_once():
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    ensure_database_exists()
    ensure_schema()
    init_default_courses()
    _BOOTSTRAPPED = True

bootstrap_once()  # run during import

# ---------------- Auth helpers ----------------
def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    pwd_hash = hashlib.sha256((password + salt).encode()).hexdigest()
    return f"{salt}${pwd_hash}"

def verify_password(password: str, password_hash: str) -> bool:
    try:
        salt, pwd_hash = password_hash.split("$")
        return hashlib.sha256((password + salt).encode()).hexdigest() == pwd_hash
    except Exception:
        return False

def create_session_token() -> str:
    return secrets.token_urlsafe(32)

def create_user_session(user_id: str, hours: int = 24) -> str:
    token = create_session_token()
    expires_at = datetime.now() + timedelta(hours=hours)
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""INSERT INTO user_sessions (session_token, user_id, expires_at) VALUES (%s,%s,%s)""",
                    (token, user_id, expires_at))
    return token

def verify_session(token: str) -> Optional[Dict[str, Any]]:
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT s.user_id, s.expires_at, u.username, u.is_active
            FROM user_sessions s JOIN users u ON s.user_id = u.user_id
            WHERE s.session_token = %s
        """, (token,))
        s = cur.fetchone()
        if not s:
            return None
        if s["expires_at"] < datetime.now():
            cur.execute("DELETE FROM user_sessions WHERE session_token=%s", (token,))
            return None
        if not s["is_active"]:
            return None
        cur.execute("""UPDATE user_sessions SET last_accessed=CURRENT_TIMESTAMP WHERE session_token=%s""", (token,))
        return {"user_id": s["user_id"], "username": s["username"]}

async def get_current_user(authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Authorization header missing or invalid")
    token = authorization.replace("Bearer ", "")
    user = verify_session(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return user

def get_user_courses(user_id: str) -> List[str]:
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""SELECT course_id FROM user_courses WHERE user_id=%s""", (user_id,))
        return [r["course_id"] for r in cur.fetchall()]

# ---------------- Azure OpenAI ----------------
_EMBED_CLIENT: Optional[AzureOpenAI] = None
_LLM_CLIENT: Optional[AzureOpenAI] = None

def get_embed_client() -> AzureOpenAI:
    global _EMBED_CLIENT
    if _EMBED_CLIENT is None:
        _EMBED_CLIENT = AzureOpenAI(
            azure_endpoint=clean(require("AZURE_OPENAI_EMBED_ENDPOINT")),
            api_key=clean(os.getenv("AZURE_OPENAI_EMBED_API_KEY") or require("AZURE_OPENAI_API_KEY")),
            api_version=clean(os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")),
        )
    return _EMBED_CLIENT

def get_llm_client() -> AzureOpenAI:
    global _LLM_CLIENT
    if _LLM_CLIENT is None:
        _LLM_CLIENT = AzureOpenAI(
            azure_endpoint=clean(require("AZURE_OPENAI_ENDPOINT")),
            api_key=clean(require("AZURE_OPENAI_API_KEY")),
            api_version=clean(os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15")),
        )
    return _LLM_CLIENT

def embed_query_text(q: str) -> List[float]:
    dep = clean(require("AZURE_OPENAI_EMBED_DEPLOYMENT_NAME"))
    r = get_embed_client().embeddings.create(input=q, model=dep)
    return r.data[0].embedding

def embed_documents(texts: List[str]) -> List[List[float]]:
    dep = clean(require("AZURE_OPENAI_EMBED_DEPLOYMENT_NAME"))
    r = get_embed_client().embeddings.create(input=texts, model=dep)
    return [d.embedding for d in r.data]

def llm_answer(system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
    client = get_llm_client()
    model = clean(os.getenv("AZURE_OPENAI_ENGINE") or os.getenv("AZURE_OPENAI_MODEL") or "gpt-4o")
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=800,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}]
    )
    return (resp.choices[0].message.content or "").strip()

# ---------------- Whisper (Azure) ----------------
def whisper_transcribe_file(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    url = clean(require("AZURE_WHISPER_TRANSCRIBE_URL"))
    key = clean(require("AZURE_WHISPER_API_KEY"))
    files = {
        "file": (filename, io.BytesIO(file_bytes), "application/octet-stream"),
        "response_format": (None, "verbose_json"),
        "temperature": (None, "0"),
    }
    r = requests.post(url, headers={"api-key": key}, files=files, timeout=1800)
    try:
        r.raise_for_status()
    except Exception:
        raise RuntimeError(f"Whisper HTTP {r.status_code}: {r.text[:500]}")
    return r.json()

# ---------------- Extraction helpers ----------------
def extract_pdf_text_pages(pdf_bytes: bytes) -> List[Tuple[int, str]]:
    pages = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            txt = page.get_text("text")
            if txt and txt.strip():
                pages.append((i, txt))
    return pages

def extract_docx_text_chunks(docx_bytes: bytes, max_chars_per_chunk: int = 1500) -> List[Tuple[int, str]]:
    from docx import Document
    f = io.BytesIO(docx_bytes)
    doc = Document(f)
    buf, chunks, chunk_no = [], [], 1
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if not t:
            continue
        if sum(len(x) for x in buf) + len(t) + 1 > max_chars_per_chunk:
            if buf:
                chunks.append((chunk_no, "\n".join(buf)))
                chunk_no += 1
                buf = []
        buf.append(t)
    if buf:
        chunks.append((chunk_no, "\n".join(buf)))
    return chunks

# ---------------- Scan helpers (skip by filename) ----------------
def _list_course_blobs(bsvc: BlobServiceClient, container: str, folder: str, prefixes: List[str]):
    """Yield blob names from multiple candidate prefixes under a course folder. Dedup across prefixes."""
    seen = set()
    cc = bsvc.get_container_client(container)
    for pref in prefixes:
        for b in cc.list_blobs(name_starts_with=pref):
            if b.name in seen:
                continue
            seen.add(b.name)
            yield b.name

def _scan_docs_for_course(bsvc: BlobServiceClient, container: str, folder: str) -> List[str]:
    DOC_EXT = (".pdf", ".docx")
    prefixes = [f"{folder}/documents/", f"{folder}/"]
    out = []
    for name in _list_course_blobs(bsvc, container, folder, prefixes):
        if name.lower().endswith(DOC_EXT):
            out.append(name)
    return out

def _scan_videos_for_course(bsvc: BlobServiceClient, container: str, folder: str) -> List[str]:
    VID_EXT = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi")
    prefixes = [f"{folder}/videos/", f"{folder}/"]
    out = []
    for name in _list_course_blobs(bsvc, container, folder, prefixes):
        if name.lower().endswith(VID_EXT):
            out.append(name)
    return out

# ---------------- Ingest (skip if filename already exists) ----------------
def ingest_doc_from_blob(container: str, blob_path: str, course_id: str) -> Dict[str, Any]:
    """Ingest a document only if its filename hasn't been seen before (global uniqueness)."""
    filename = os.path.basename(blob_path).lower()

    # Skip if we already have this filename
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM document WHERE lower(filename) = %s", (filename,))
        if cur.fetchone():
            return {"skipped": True, "reason": "duplicate_filename", "filename": filename}

    bsvc = blob_service()
    bc = bsvc.get_blob_client(container=container, blob=blob_path)
    try:
        raw = bc.download_blob().readall()
    except Exception as e:
        return {"skipped": True, "reason": f"Failed to download blob: {str(e)}", "filename": filename}

    title = os.path.splitext(os.path.basename(blob_path))[0]
    uri = blob_url(container, blob_path)
    ext = os.path.splitext(blob_path)[1].lower()

    if ext == ".pdf":
        pages = extract_pdf_text_pages(raw)
    elif ext == ".docx":
        pages = extract_docx_text_chunks(raw)
    else:
        return {"skipped": True, "reason": f"Unsupported extension {ext}", "filename": filename}

    if not pages:
        return {"skipped": True, "reason": "No text extracted", "filename": filename}

    texts = [t for _, t in pages]
    embs = embed_documents(texts)
    doc_id = f"doc::{uuid.uuid4().hex}"

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO document (doc_id, course_id, title, source_pdf_uri, blob_path, filename, upload_method)
            VALUES (%s,%s,%s,%s,%s,%s,'auto_scan')
        """, (doc_id, course_id, title, uri, blob_path, filename))

        for (page_no, text), emb in zip(pages, embs):
            cur.execute("""
                INSERT INTO text_chunk (chunk_id, doc_id, page_no, text, embedding)
                VALUES (%s,%s,%s,%s,%s)
            """, (f"pg::{uuid.uuid4().hex}", doc_id, int(page_no), text, emb))

    return {"success": True, "pages": len(pages), "doc_id": doc_id, "title": title, "uri": uri, "filename": filename}

def _load_course_catalog() -> List[Dict[str, Any]]:
    """Return all active courses with their alias keys for matching."""
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT course_id, course_name, blob_folder
            FROM courses
            WHERE is_active = TRUE
        """)
        rows = cur.fetchall()
    # Build alias set for each course (id, name, folder, normalized variants)
    out = []
    for r in rows:
        cid = r["course_id"]
        name = (r.get("course_name") or "").strip()
        folder = (r.get("blob_folder") or "").strip()
        aliases = {
            cid.lower(),
            name.lower(),
            folder.lower(),
            name.replace(" ", "").lower(),          # e.g., "Machine Learning" -> "machinelearning"
            folder.replace(" ", "").lower(),        # e.g., "Course-1(Cloud)" -> "course-1(cloud)"
            cid.replace("-", " ").lower(),          # e.g., "course-1" -> "course 1"
        }
        # also add simple “cloud/devops/ml” shortcuts if obvious
        for token in re.split(r"[^a-zA-Z0-9]+", name.lower()):
            if token:
                aliases.add(token)
        out.append({
            "course_id": cid,
            "course_name": name,
            "blob_folder": folder,
            "aliases": aliases
        })
    return out

def _resolve_courses_from_text(query_text: str, enrolled_ids: List[str]) -> Tuple[List[str], List[str]]:
    """
    From the user query, figure out which courses are mentioned.
    Returns (mentioned_enrolled_ids, unknown_mentions_as_strings).

    If none are mentioned, returns ([], []) so caller can default to all enrolled.
    """
    q = query_text.lower()
    catalog = _load_course_catalog()

    mentioned_ids = set()
    unknown_labels = set()

    # naive string contains check against aliases
    for c in catalog:
        hit = False
        for a in c["aliases"]:
            if a and a in q:
                hit = True
                break
        if hit:
            if c["course_id"] in enrolled_ids:
                mentioned_ids.add(c["course_id"])
            else:
                # Remember what they asked for but don't have
                unknown_labels.add(c["course_name"] or c["blob_folder"] or c["course_id"])

    # Also catch “course 1”, “course 2”, “course-3” patterns
    for m in re.findall(r"\bcourse[-\s]?(\d+)\b", q):
        cid = f"course-{m}"
        # See if that ID exists in catalog
        match = next((c for c in catalog if c["course_id"].lower() == cid), None)
        if match:
            if match["course_id"] in enrolled_ids:
                mentioned_ids.add(match["course_id"])
            else:
                unknown_labels.add(match["course_name"] or match["blob_folder"] or match["course_id"])

    return list(mentioned_ids), list(unknown_labels)


def ingest_video_from_blob(container: str, blob_path: str, course_id: str) -> Dict[str, Any]:
    """Ingest a video only if its filename hasn't been seen before (global uniqueness)."""
    filename = os.path.basename(blob_path).lower()

    # Skip if we already have this filename
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT lesson_id FROM lesson WHERE lower(filename) = %s", (filename,))
        if cur.fetchone():
            return {"skipped": True, "reason": "duplicate_filename", "filename": filename}

    bsvc = blob_service()
    bc = bsvc.get_blob_client(container=container, blob=blob_path)
    try:
        video_bytes = bc.download_blob().readall()
    except Exception as e:
        return {"skipped": True, "reason": f"Failed to download blob: {str(e)}", "filename": filename}

    video_uri = blob_url(container, blob_path)
    title = os.path.splitext(os.path.basename(blob_path))[0]
    lesson_id = f"lesson::{uuid.uuid4().hex}"

    # Transcribe and embed
    try:
        tj = whisper_transcribe_file(video_bytes, os.path.basename(blob_path))
    except Exception as e:
        return {"skipped": True, "reason": f"Transcription failed: {str(e)}", "filename": filename}

    segments = tj.get("segments", []) or []
    if not segments and tj.get("text"):
        segments = [{"start": 0.0, "end": max(1.0, len(tj["text"]) / 6.0), "text": tj["text"]}]

    texts = [s["text"] for s in segments if s.get("text")]
    if not texts:
        return {"skipped": True, "reason": "No transcription generated", "filename": filename}

    embs = embed_documents(texts)

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            INSERT INTO lesson (lesson_id, course_id, title, source_video_uri, blob_path, filename, upload_method)
            VALUES (%s,%s,%s,%s,%s,%s,'auto_scan')
        """, (lesson_id, course_id, title, video_uri, blob_path, filename))

        for s, emb in zip(segments, embs):
            s_ms = int(float(s.get("start", 0.0)) * 1000)
            e_ms = int(float(s.get("end", 0.0)) * 1000)
            cur.execute("""
                INSERT INTO text_chunk (chunk_id, lesson_id, ts_start_ms, ts_end_ms, text, embedding)
                VALUES (%s,%s,%s,%s,%s,%s)
            """, (f"ts::{uuid.uuid4().hex}", lesson_id, s_ms, e_ms, s["text"], emb))

    return {"success": True, "segments": len(segments), "lesson_id": lesson_id, "title": title,
            "uri": video_uri, "filename": filename}

# ---------------- Retrieval ----------------
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a, b) / (na * nb))

def _clean_llm_output(text: str) -> str:
    """
    Remove any 'Answer:', 'Key Points:', 'Sources', 'References' headings
    and trailing source-like bullet lists if the LLM adds them.
    Keep the answer as natural prose.
    """
    if not text:
        return text

    # Strip common headings
    patterns = [
        r"^\s*answer\s*:\s*", 
        r"^\s*response\s*:\s*",
    ]
    out = text.strip()
    for p in patterns:
        out = re.sub(p, "", out, flags=re.IGNORECASE)

    # Remove inline 'Sources consulted' / 'References' sections and following lines
    out = re.sub(
        r"(?:^|\n)\s*(sources\s*consulted|references|sources)\s*:.*",
        "",
        out,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # If the model tried to format bullets for sources, drop lines that look like source bullets
    cleaned_lines = []
    for line in out.splitlines():
        if re.match(r"^\s*-\s*\[?(video|document|pdf|link)\b", line.strip(), flags=re.IGNORECASE):
            continue
        cleaned_lines.append(line)
    out = "\n".join(cleaned_lines).strip()

    return out


def _as_vec(emb: Any) -> Optional[np.ndarray]:
    if isinstance(emb, list):
        return np.array(emb, dtype=np.float32)
    if isinstance(emb, str):
        try:
            return np.array(json.loads(emb), dtype=np.float32)
        except Exception:
            return None
    return None

def vector_search(qvec: List[float], course_ids: List[str], limit: int = 15) -> List[Dict[str, Any]]:
    q = np.array(qvec, dtype=np.float32)
    sql = """
        SELECT tc.*, 
               d.title as doc_title, d.source_pdf_uri, d.course_id as doc_course_id,
               l.title as lesson_title, l.source_video_uri, l.course_id as lesson_course_id
        FROM text_chunk tc
        LEFT JOIN document d ON tc.doc_id = d.doc_id
        LEFT JOIN lesson l ON tc.lesson_id = l.lesson_id
        WHERE (d.course_id = ANY(%s) OR l.course_id = ANY(%s))
        ORDER BY tc.chunk_id DESC 
        LIMIT 1000
    """
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute(sql, (course_ids, course_ids))
        rows = cur.fetchall()
    scored: List[Dict[str, Any]] = []
    for r in rows:
        v = _as_vec(r.get("embedding"))
        if v is None: continue
        s = cosine_sim(q, v)
        r2 = dict(r); r2["_score"] = s
        scored.append(r2)
    scored.sort(key=lambda x: x["_score"], reverse=True)
    return scored[:limit]

def build_clip(video_uri: str, segs: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [s for s in segs if s.get("ts_start_ms") is not None and s.get("ts_end_ms") is not None]
    if not valid: return {}
    s_ms = min(s["ts_start_ms"] for s in valid)
    e_ms = max(s["ts_end_ms"] for s in valid)
    pad = int(clip_pad_s() * 1000)
    s_ms = max(0, s_ms - pad); e_ms = max(s_ms + 1000, e_ms + pad)
    clip_url = f"{video_uri}#t={s_ms/1000:.2f},{e_ms/1000:.2f}"
    return {"video_uri": video_uri, "start_ms": s_ms, "end_ms": e_ms,
            "start_time": f"{s_ms//60000:02d}:{(s_ms//1000)%60:02d}",
            "end_time": f"{e_ms//60000:02d}:{(e_ms//1000)%60:02d}",
            "clip_url": clip_url}

def format_references(hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    document_refs, video_refs = [], []
    doc_seen, video_seen = set(), set()
    for h in hits:
        if h.get("doc_id") and h["doc_id"] not in doc_seen:
            doc_seen.add(h["doc_id"])
            document_refs.append({
                "doc_id": h["doc_id"],
                "title": h.get("doc_title") or "Untitled Document",
                "page": h.get("page_no"),
                "url": h.get("source_pdf_uri"),
                "relevance_score": round(h.get("_score", 0), 3)
            })
        if h.get("lesson_id") and h["lesson_id"] not in video_seen:
            video_seen.add(h["lesson_id"])
            ts_ms = h.get("ts_start_ms")
            video_refs.append({
                "lesson_id": h["lesson_id"],
                "title": h.get("lesson_title") or "Untitled Video",
                "timestamp_ms": ts_ms,
                "timestamp": f"{ts_ms//60000:02d}:{(ts_ms//1000)%60:02d}" if ts_ms else None,
                "url": h.get("source_video_uri"),
                "relevance_score": round(h.get("_score", 0), 3)
            })
    return {"documents": document_refs[:5], "videos": video_refs[:3]}

# ---------------- Models ----------------
class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6)
    course_ids: List[str] = Field(..., min_items=1)  # accepts id/name/folder

class LoginRequest(BaseModel):
    username: str
    password: str

class QueryRequest(BaseModel):
    query: str
    include_video_clips: bool = True

# ---------------- API ----------------
APP = FastAPI(title="EduTech RAG System v3.1",
              description="Auth + multi-course + RAG (skip duplicates by filename; no startup hook)",
              version="3.1.0")

APP.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@APP.get("/health")
def health():
    try:
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM text_chunk"); n_chunks = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM document"); n_docs = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM lesson"); n_videos = cur.fetchone()["n"]
            cur.execute("SELECT COUNT(*) AS n FROM users"); n_users = cur.fetchone()["n"]
    except Exception as e:
        return JSONResponse({"error": "Database connection failed", "details": str(e)}, status_code=500)
    return {"status": "healthy", "database": {"chunks": n_chunks, "documents": n_docs,
                                              "videos": n_videos, "users": n_users}}

# -------- Courses / Auth --------
@APP.get("/courses/available")
def list_available_courses():
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT course_id, course_name, description, blob_folder
            FROM courses WHERE is_active = TRUE ORDER BY course_id
        """)
        courses = cur.fetchall()
    return {"success": True, "courses": [
        {"course_id": c["course_id"], "name": c["course_name"],
         "description": c.get("description"), "folder": c.get("blob_folder")} for c in courses
    ]}

@APP.post("/auth/register")
def register(request: RegisterRequest):
    username = request.username.strip().lower()
    requested = [c.strip() for c in request.course_ids]

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT course_id, course_name, blob_folder
            FROM courses WHERE is_active=TRUE
              AND (course_id = ANY(%s) OR course_name = ANY(%s) OR blob_folder = ANY(%s))
        """, (requested, requested, requested))
        rows = cur.fetchall()

    if not rows:
        raise HTTPException(status_code=400, detail=f"Invalid course IDs: {requested}")

    alias_to_id: Dict[str, str] = {}
    for r in rows:
        alias_to_id[r["course_id"]] = r["course_id"]
        if r.get("course_name"): alias_to_id[r["course_name"]] = r["course_id"]
        if r.get("blob_folder"): alias_to_id[r["blob_folder"]] = r["course_id"]

    invalid = [x for x in requested if x not in alias_to_id]
    if invalid:
        raise HTTPException(status_code=400, detail=f"Invalid course IDs: {invalid}")

    canonical = [alias_to_id[x] for x in requested]

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT user_id FROM users WHERE username=%s", (username,))
        if cur.fetchone():
            raise HTTPException(status_code=400, detail="Username already exists")
        user_id = f"user::{uuid.uuid4().hex}"
        password_hash = hash_password(request.password)
        cur.execute("""INSERT INTO users (user_id, username, password_hash) VALUES (%s,%s,%s)""",
                    (user_id, username, password_hash))
        for cid in canonical:
            cur.execute("""INSERT INTO user_courses (user_id, course_id)
                           VALUES (%s,%s) ON CONFLICT DO NOTHING""", (user_id, cid))

    token = create_user_session(user_id)
    return {"success": True, "message": "Registration successful",
            "user": {"user_id": user_id, "username": username, "enrolled_courses": canonical},
            "session_token": token, "expires_in_hours": 24}

@APP.post("/auth/login")
def login(request: LoginRequest):
    username = request.username.strip().lower()
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""SELECT user_id, password_hash, is_active FROM users WHERE username=%s""", (username,))
        user = cur.fetchone()
        if not user or not user["is_active"] or not verify_password(request.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid username or password")
        cur.execute("""
            SELECT c.course_id, c.course_name
            FROM user_courses uc JOIN courses c ON uc.course_id = c.course_id
            WHERE uc.user_id=%s
        """, (user["user_id"],))
        courses = cur.fetchall()
        cur.execute("""UPDATE users SET last_login=CURRENT_TIMESTAMP WHERE user_id=%s""", (user["user_id"],))
    token = create_user_session(user["user_id"])
    return {"success": True, "message": "Login successful",
            "user": {"username": username,
                     "enrolled_courses": [{"course_id": c["course_id"], "name": c["course_name"]} for c in courses]},
            "session_token": token, "expires_in_hours": 24}

@APP.post("/auth/logout")
async def logout(current_user: Dict[str, Any] = Depends(get_current_user),
                 authorization: str = Header(...)):
    token = authorization.replace("Bearer ", "")
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM user_sessions WHERE session_token=%s", (token,))
    return {"success": True, "message": "Logged out successfully"}

@APP.get("/auth/me")
async def me(current_user: Dict[str, Any] = Depends(get_current_user)):
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT c.course_id, c.course_name, c.description, uc.enrolled_at
            FROM user_courses uc JOIN courses c ON uc.course_id = c.course_id
            WHERE uc.user_id=%s ORDER BY uc.enrolled_at DESC
        """, (current_user["user_id"],))
        courses = cur.fetchall()
    return {"success": True, "user": {"username": current_user["username"],
                                      "user_id": current_user["user_id"],
                                      "enrolled_courses": [
                                          {"course_id": c["course_id"], "name": c["course_name"],
                                           "description": c.get("description"),
                                           "enrolled_at": str(c.get("enrolled_at"))} for c in courses
                                      ]}}

# -------- Admin: scan courses from blob (SKIPS DUPLICATES BY FILENAME) --------
@APP.post("/admin/scan-courses")
async def scan_and_ingest_all_courses(
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Scan blob storage and ingest documents/videos for ALL active courses.
    If a file name was already processed earlier (any course), it's SKIPPED.
    Supports both nested (Course-X(...)/documents/) and flat (Course-X(...)/) layouts.
    """
    bsvc = blob_service()
    docs_container = clean(os.getenv("AZURE_BLOB_CONTAINER_DOCS", "documents"))
    videos_container = clean(os.getenv("AZURE_BLOB_CONTAINER_VIDEOS", "videos"))

    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""SELECT course_id, course_name, blob_folder
                       FROM courses WHERE is_active = TRUE ORDER BY course_id""")
        courses = cur.fetchall()

    results = {
        "courses_processed": 0,
        "documents_ingested": 0,
        "documents_skipped": 0,
        "videos_ingested": 0,
        "videos_skipped": 0,
        "details": []
    }

    for c in courses:
        cid, cname, folder = c["course_id"], c["course_name"], c["blob_folder"]
        course_result = {
            "course_id": cid,
            "course_name": cname,
            "folder": folder,
            "documents": {"ingested": 0, "skipped": 0},
            "videos": {"ingested": 0, "skipped": 0},
            "errors": []
        }

        # Documents
        try:
            doc_blobs = _scan_docs_for_course(bsvc, docs_container, folder)
            for blob_name in doc_blobs:
                r = ingest_doc_from_blob(docs_container, blob_name, cid)
                if r.get("success"):
                    course_result["documents"]["ingested"] += 1
                    results["documents_ingested"] += 1
                elif r.get("skipped") and r.get("reason") == "duplicate_filename":
                    course_result["documents"]["skipped"] += 1
                    results["documents_skipped"] += 1
                else:
                    course_result["errors"].append({
                        "type": "document", "file": blob_name, "error": r.get("reason", "Unknown")
                    })
        except Exception as e:
            course_result["errors"].append({"type": "document_scan", "error": str(e)})

        # Videos
        try:
            vid_blobs = _scan_videos_for_course(bsvc, videos_container, folder)
            for blob_name in vid_blobs:
                r = ingest_video_from_blob(videos_container, blob_name, cid)
                if r.get("success"):
                    course_result["videos"]["ingested"] += 1
                    results["videos_ingested"] += 1
                elif r.get("skipped") and r.get("reason") == "duplicate_filename":
                    course_result["videos"]["skipped"] += 1
                    results["videos_skipped"] += 1
                else:
                    course_result["errors"].append({
                        "type": "video", "file": blob_name, "error": r.get("reason", "Unknown")
                    })
        except Exception as e:
            course_result["errors"].append({"type": "video_scan", "error": str(e)})

        results["details"].append(course_result)
        results["courses_processed"] += 1

    return {"success": True, "summary": results}

# -------- Query --------
@APP.post("/chat/query")
async def chat_query(request: QueryRequest, current_user: Dict[str, Any] = Depends(get_current_user)):
    query = (request.query or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")

    # What courses can the user access?
    enrolled_course_ids = get_user_courses(current_user["user_id"])
    if not enrolled_course_ids:
        return {
            "success": True,
            "query": query,
            "answer": "You aren’t enrolled in any courses yet. Please enroll in at least one course and try again.",
            "confidence": "none",
            "references": {"documents": [], "videos": []},
            "video_clip": None,
            "relevance_score": 0.0,
        }

    # See if the question mentions any course(s)
    mentioned_enrolled, unknown_mentions = _resolve_courses_from_text(query, enrolled_course_ids)

    # If user asked for course(s) they don't have
    if unknown_mentions and not mentioned_enrolled:
        enrolled_list = []
        with pg_conn() as conn, conn.cursor() as cur:
            cur.execute("""
                SELECT course_id, course_name FROM courses
                WHERE course_id = ANY(%s)
            """, (enrolled_course_ids,))
            for r in cur.fetchall():
                enrolled_list.append(r["course_name"] or r["course_id"])
        return {
            "success": True,
            "query": query,
            "answer": (
                "I don’t have access to that course: "
                + ", ".join(sorted(set(unknown_mentions)))
                + ". You’re currently enrolled in "
                + (", ".join(sorted(enrolled_list)) or "no courses")
                + ". Ask about one of your enrolled courses, or enroll in the requested course."
            ),
            "confidence": "none",
            "references": {"documents": [], "videos": []},
            "video_clip": None,
            "relevance_score": 0.0,
        }

    # Scope: mentioned enrolled courses → search only those; otherwise all enrolled
    scoped_courses = mentioned_enrolled if mentioned_enrolled else enrolled_course_ids

    # Embed the question
    try:
        qvec = embed_query_text(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to embed query: {str(e)}")

    # Retrieve hits from scoped courses
    hits = vector_search(qvec, scoped_courses, limit=20)

    if not hits:
        return {
            "success": True,
            "query": query,
            "answer": (
                "I couldn’t find material in your enrolled course content that directly answers this. "
                "Try rephrasing with specific keywords or the exact topic/module name."
            ),
            "confidence": "none",
            "references": {"documents": [], "videos": []},
            "video_clip": None,
            "relevance_score": 0.0,
        }

    # Build concise yet rich context for LLM (but don’t force headings in the answer)
    ctx_parts = []
    for h in hits[:12]:
        text = (h.get("text") or "").strip()
        if not text:
            continue
        if h.get("doc_id"):
            src = f"[Document: {h.get('doc_title','Unknown')}, Page {h.get('page_no','?')}]"
        else:
            ts = h.get("ts_start_ms", 0)
            src = f"[Video: {h.get('lesson_title','Unknown')}, Time {ts//60000:02d}:{(ts//1000)%60:02d}]"
        snippet = text if len(text) <= 1000 else (text[:980] + " …")
        ctx_parts.append(f"{src}\n{snippet}")
    context_text = "\n\n---\n\n".join(ctx_parts)

    system_prompt = (
        "You are an educational assistant. Use ONLY the provided context below, which is extracted from the "
        "student’s enrolled courses. Provide a clear, natural answer like a helpful tutor would—no section headings, "
        "no 'Answer:' labels, and no source lists. If the context is insufficient, say so briefly and suggest the "
        "closest related ideas from the context without inventing facts."
    )

    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Context from course materials:\n{context_text}\n\n"
        "Write a concise, natural answer in 4–8 sentences. Do not include a 'Sources' or 'References' section. "
        "Do not use headings or labels. If steps are explicitly asked, you may use a short, simple list."
    )

    try:
        raw_answer = llm_answer(system_prompt, user_prompt, temperature=0.2)
        answer = _clean_llm_output(raw_answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")

    # Confidence & references for the UI (references are shown separately in your cards)
    avg_score = sum(h.get("_score", 0) for h in hits[:5]) / min(5, len(hits))
    confidence = "high" if avg_score > 0.8 else ("medium" if avg_score > 0.6 else "low")
    references = format_references(hits)

    # Optional best video clip
    video_clip = None
    if request.include_video_clips:
        groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        uris: Dict[str, str] = {}
        for h in hits:
            if h.get("lesson_id") and h.get("ts_start_ms") is not None:
                lid = h["lesson_id"]; groups[lid].append(h)
                if h.get("source_video_uri"): uris[lid] = h["source_video_uri"]
        best, score = None, 0
        for lid, segs in groups.items():
            if lid not in uris:
                continue
            valid = [s for s in segs if s.get("ts_start_ms") is not None and s.get("ts_end_ms") is not None]
            if not valid:
                continue
            s_ms = min(s["ts_start_ms"] for s in valid)
            e_ms = max(s["ts_end_ms"] for s in valid)
            pad = int(clip_pad_s() * 1000)
            s_ms = max(0, s_ms - pad); e_ms = max(s_ms + 1000, e_ms + pad)
            clip_url = f"{uris[lid]}#t={s_ms/1000:.2f},{e_ms/1000:.2f}"
            score_val = len(valid) * sum(x.get("_score", 0) for x in valid)
            if score_val > score:
                score = score_val
                video_clip = {
                    "video_uri": uris[lid],
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "start_time": f"{s_ms//60000:02d}:{(s_ms//1000)%60:02d}",
                    "end_time": f"{e_ms//60000:02d}:{(e_ms//1000)%60:02d}",
                    "clip_url": clip_url
                }

    return {
        "success": True,
        "query": query,
        "answer": answer.strip(),
        "confidence": confidence,
        "references": references,   # still available to your UI, but NOT embedded in the answer text
        "video_clip": video_clip,
        "context_sources": min(12, len(hits)),
        "relevance_score": round(avg_score, 3),
    }


# -------- Optional browse (kept for convenience; safe to remove) --------
@APP.get("/my/documents")
async def list_my_documents(current_user: Dict[str, Any] = Depends(get_current_user), limit: int = 50):
    courses = get_user_courses(current_user["user_id"])
    if not courses: return {"total": 0, "documents": []}
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT d.*, c.course_name
            FROM document d JOIN courses c ON d.course_id = c.course_id
            WHERE d.course_id = ANY(%s)
            ORDER BY d.created_at DESC
            LIMIT %s
        """, (courses, limit))
        docs = cur.fetchall()
    return {"total": len(docs), "documents": [
        {"doc_id": d["doc_id"], "title": d.get("title"), "course_name": d.get("course_name"),
         "url": d.get("source_pdf_uri"),
         "created_at": str(d.get("created_at")) if d.get("created_at") else None} for d in docs
    ]}

@APP.get("/my/videos")
async def list_my_videos(current_user: Dict[str, Any] = Depends(get_current_user), limit: int = 50):
    courses = get_user_courses(current_user["user_id"])
    if not courses: return {"total": 0, "videos": []}
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT l.*, c.course_name
            FROM lesson l JOIN courses c ON l.course_id = c.course_id
            WHERE l.course_id = ANY(%s)
            ORDER BY l.created_at DESC
            LIMIT %s
        """, (courses, limit))
        vids = cur.fetchall()
    return {"total": len(vids), "videos": [
        {"lesson_id": v["lesson_id"], "title": v.get("title"),
         "course_name": v.get("course_name"),
         "url": v.get("source_video_uri"),
         "created_at": str(v.get("created_at")) if v.get("created_at") else None}
        for v in vids
    ]}

@APP.get("/my/stats")
async def get_my_stats(current_user: Dict[str, Any] = Depends(get_current_user)):
    courses = get_user_courses(current_user["user_id"])
    with pg_conn() as conn, conn.cursor() as cur:
        cur.execute("""SELECT COUNT(*) AS total FROM document WHERE course_id = ANY(%s)""", (courses,))
        doc_cnt = cur.fetchone()["total"]
        cur.execute("""SELECT COUNT(*) AS total FROM lesson WHERE course_id = ANY(%s)""", (courses,))
        vid_cnt = cur.fetchone()["total"]
        cur.execute("""
            SELECT COUNT(*) AS total
            FROM text_chunk tc
            LEFT JOIN document d ON tc.doc_id = d.doc_id
            LEFT JOIN lesson l ON tc.lesson_id = l.lesson_id
            WHERE d.course_id = ANY(%s) OR l.course_id = ANY(%s)
        """, (courses, courses))
        chunk_cnt = cur.fetchone()["total"]
    return {"success": True, "enrolled_courses": len(courses),
            "statistics": {"documents": doc_cnt, "videos": vid_cnt, "searchable_chunks": chunk_cnt}}

# ---------------- Run ----------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(APP, host="0.0.0.0", port=port)
