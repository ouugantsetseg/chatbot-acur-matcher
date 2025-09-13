from __future__ import annotations
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from typing import List, Optional, Tuple
from fastapi.middleware.cors import CORSMiddleware

import json
import os
import re
import threading

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# rapidfuzz is fast & lightweight for string similarities
from rapidfuzz.distance import Levenshtein, JaroWinkler

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

try:
    import requests
except Exception:
    requests = None

# -----------------------------
# Config
# -----------------------------

TOP_K = 5                        # how many alternates to return

# Hybrid weights (sum to 1.0)
W_COSINE = 0.55
W_JACCARD = 0.15
W_JARO = 0.15
W_LEV = 0.15

TOKEN_PATTERN = re.compile(r"[a-z0-9']+")

UNI_REPL = {
    "\u2013":"-", "\u2014":"-", "\u2018":"'", "\u2019":"'", "\u201c":'"', "\u201d":'"'
}

def normalize_text(s: str) -> str:
    s = (s or "").translate(str.maketrans(UNI_REPL))  # fix smart quotes/dashes
    return re.sub(r"\s+", " ", s).strip()

def stem_token(t: str) -> str:
    # tiny stemmer: singularize basic English plurals
    if len(t) > 4 and t.endswith("ies"):   # policies -> policy
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("es"):    # classes -> class
        return t[:-2]
    if len(t) > 3 and t.endswith("s"):     # discounts -> discount
        return t[:-1]
    return t

def tokenize_norm(text: str) -> list[str]:
    text = normalize_text(text.lower())
    return [stem_token(tok) for tok in TOKEN_PATTERN.findall(text)]

def tokenize(text: str) -> List[str]:
    return TOKEN_PATTERN.findall(text.lower())

# -----------------------------
# Data Models
# -----------------------------
class FAQItem(BaseModel):
    question: str
    answer: str
    id: Optional[str] = None
    tags: Optional[List[str] | dict | str] = None

class MatchResponse(BaseModel):
    answer: str
    score: float
    question: str
    id: Optional[str] = None
    alternates: List[dict]

class ReloadBody(BaseModel):
    source: Optional[str] = None  # "file" | "url" | "mysql"
    path: Optional[str] = None       # for file
    url: Optional[str] = None        # for url

    # MySQL fields
    mysql_dsn: Optional[str] = 'root:uuganaa@localhost:3306/wordpress_db'  # e.g. mysql+pymysql://user:pass@host:3306/db
    table: Optional[str] = 'faqs'      # default: faqs
    question_col: Optional[str] = 'question'  # default: question
    answer_col: Optional[str] = 'answer'    # default: answer
    id_col: Optional[str] = 'id'        # default: id
    tags_col: Optional[str] = 'tags'      # optional

# -----------------------------
# Index / State
# -----------------------------
class Index:
    def __init__(self):
        self._lock = threading.RLock()
        self.faqs: List[FAQItem] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf = None
        self.questions_norm: List[str] = []
        self._engine: Optional[Engine] = None
        # thresholds & defaults
        self.MATCH_THRESHOLD: float = float(os.getenv("FAQ_MATCH_THRESHOLD", "0.45"))
        self.DEFAULT_FALLBACK: str = os.getenv(
            "FAQ_FALLBACK_TEXT",
            "I couldn't find a great match. Please rephrase, or leave your email so our team can follow up."
        )

    def load_faqs(self, source: str = "file", url: Optional[str] = None,
                   mysql_dsn: Optional[str] = None, table: Optional[str] = None,
                   question_col: Optional[str] = None, answer_col: Optional[str] = None,
                   id_col: Optional[str] = None, tags_col: Optional[str] = None):
        with self._lock:
            if source == "url":
                if not url:
                    raise ValueError("URL not provided")
                if requests is None:
                    raise RuntimeError("'requests' not available to fetch URL")
                resp = requests.get(url, timeout=20)
                resp.raise_for_status()
                data = resp.json()
                items = self.normalize_text(data)

            elif source == "mysql":
                dsn = mysql_dsn or os.getenv("FAQ_MYSQL_DSN")
                if not dsn:
                    # build from individual env vars if provided
                    host = os.getenv("FAQ_MYSQL_HOST", "127.0.0.1")
                    port = os.getenv("FAQ_MYSQL_PORT", "3306")
                    user = os.getenv("FAQ_MYSQL_USER")
                    pwd = os.getenv("FAQ_MYSQL_PASSWORD")
                    db = os.getenv("FAQ_MYSQL_DB")
                    if not (user and pwd and db):
                        raise ValueError("MySQL DSN or credentials not provided")
                    dsn = f"mysql+pymysql://{user}:{pwd}@{host}:{port}/{db}?charset=utf8mb4"
                tbl = table or os.getenv("FAQ_MYSQL_TABLE", "faqs")
                q_col = question_col or os.getenv("FAQ_MYSQL_QUESTION_COL", "question")
                a_col = answer_col or os.getenv("FAQ_MYSQL_ANSWER_COL", "answer")
                idc = id_col or os.getenv("FAQ_MYSQL_ID_COL", "id")
                t_col = tags_col or os.getenv("FAQ_MYSQL_TAGS_COL", "tags")

                self._engine = create_engine(dsn, pool_pre_ping=True)
                sql = text(f"SELECT {idc} AS id, {q_col} AS question, {a_col} AS answer, {t_col} AS tags FROM {tbl}")
                rows = []
                with self._engine.connect() as conn:
                    for r in conn.execute(sql):
                        rows.append({"id": str(r.id), "question": r.question, "answer": r.answer, "tags": r.tags})
                items = self.normalize_text(rows)

            else:  # file
                if not path:
                    path = DEFAULT_FAQ_PATH
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                items = self.normalize_text(data)

            if not items:
                raise ValueError("No valid FAQ entries found")

            self.faqs = items
            self._build_index()

    def normalize_text(self, data: list[dict]) -> List[FAQItem]:
        items: List[FAQItem] = []
        for i, row in enumerate(data):
            q = (row.get("question") or row.get("post_title") or "").strip()
            a = (row.get("answer") or row.get("post_content") or "").strip()
            if not q or not a:
                continue
            items.append(FAQItem(
                question=q,
                answer=a,
                id=str(row.get("id") or i),
                tags=row.get("tags")
            ))
        return items

    def _build_index(self):
        corpus = [f"{faq.question} {faq.answer}" for faq in self.faqs]
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            analyzer="word",
            tokenizer=tokenize_norm,
            preprocessor=None,
            min_df=1
        )
        self.tfidf = self.vectorizer.fit_transform(corpus)
        self.questions_norm = [" ".join(tokenize_norm(q)) for q in [f.question for f in self.faqs]]

    def _score_row(self, q: str, q_tokens: List[str], idx: int, cos_sim: float) -> float:
        faq = self.faqs[idx]
        cand_tokens = set(tokenize_norm(faq.question))
        q_token_set = set(q_tokens)

        inter = len(q_token_set & cand_tokens)
        union = len(q_token_set | cand_tokens) or 1
        jaccard = inter / union

        jw = JaroWinkler.normalized_similarity(q, faq.question)
        lev = Levenshtein.normalized_similarity(q, faq.question)

        score = (
            W_COSINE * max(0.0, float(cos_sim)) +
            W_JACCARD * jaccard +
            W_JARO * jw +
            W_LEV * lev
        )
        return float(max(0.0, min(1.0, score)))

    def match(self, query: str, top_k: int = TOP_K) -> Tuple[int, float, List[Tuple[int, float]]]:
        if not self.faqs:
            raise RuntimeError("Index not loaded")
        if not query or not query.strip():
            raise ValueError("Empty query")

        q = query.strip()
        q_tokens = tokenize_norm(q)
        q_vec = self.vectorizer.transform([q])
        cos_scores = cosine_similarity(q_vec, self.tfidf)[0]

        scores = []
        for i in range(len(self.faqs)):
            s = self._score_row(q, q_tokens, i, cos_scores[i])
            scores.append((i, s))

        scores.sort(key=lambda t: t[1], reverse=True)
        best_idx, best_score = scores[0]
        alternates = scores[1: top_k+1]
        return best_idx, best_score, alternates

index = Index()

# -----------------------------
# App
# -----------------------------
app = FastAPI(title="FAQ Matcher API", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def on_startup():
    # Try MySQL first if DSN present, else fallback to file
    try:
        if os.getenv("FAQ_MYSQL_DSN") or os.getenv("FAQ_MYSQL_USER"):
            index.load_faqs(source="mysql")
            print(f"Loaded {len(index.faqs)} FAQ items from MySQL")
        else:
            index.load_faqs(source="file", path=DEFAULT_FAQ_PATH)
            print(f"Loaded {len(index.faqs)} FAQ items from {DEFAULT_FAQ_PATH}")
    except Exception as e:
        print("Startup note:", e)

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/reload")
def reload_faqs(body: ReloadBody):
    try:
        if body.source == "mysql":
            index.load_faqs(
                source="mysql",
                mysql_dsn=body.mysql_dsn,
                table=body.table,
                question_col=body.question_col,
                answer_col=body.answer_col,
                id_col=body.id_col,
                tags_col=body.tags_col,
            )
        else:
            index.load_faqs(source=body.source or "file", path=body.path, url=body.url)
        return {"ok": True, "count": len(index.faqs)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/faqs")
def list_faqs(limit: int = 50, offset: int = 0):
    items = index.faqs[offset: offset + limit]
    return [i.model_dump() for i in items]

@app.get("/match", response_model=MatchResponse)
def match(
    q: str = Query(..., description="User query"),
    session_id: Optional[str] = None,
    top_k: int = Query(TOP_K, ge=0, le=20)
):
    try:
        best_idx, best_score, alternates = index.match(q, top_k=top_k)
        best = index.faqs[best_idx]

        alt_objs = [
            {
                "question": index.faqs[i].question,
                "answer": index.faqs[i].answer,
                "id": index.faqs[i].id,
                "score": float(s),
            }
            for (i, s) in alternates
        ]

        # log into chat_logs if MySQL is configured
        try:
            if index._engine is not None:
                with index._engine.begin() as conn:
                    conn.execute(
                        text("""
                            INSERT INTO chat_logs(session_id, user_query, matched_faq_id, match_score)
                            VALUES (:sid, :uq, :fid, :score)
                        """),
                        {
                            "sid": session_id or "",
                            "uq": q,
                            "fid": int(best.id) if str(best.id).isdigit() else None,
                            "score": float(best_score),
                        },
                    )
        except Exception:
            # don't fail the request if logging fails
            pass

        # low-confidence fallback
        if float(best_score) < index.MATCH_THRESHOLD:
            return MatchResponse(
                answer=index.DEFAULT_FALLBACK,
                score=float(best_score),
                question=best.question,
                id=best.id,
                alternates=alt_objs,
            )

        # confident answer
        return MatchResponse(
            answer=best.answer,
            score=float(best_score),
            question=best.question,
            id=best.id,
            alternates=alt_objs,
        )

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        # no trailing comma here!
        raise HTTPException(status_code=500, detail=str(e))
# -----------------------------
# Feedback & Escalation Endpoints
# -----------------------------
class FeedbackBody(BaseModel):
    session_id: str
    faq_id: Optional[str] = None
    helpful: bool

@app.post("/feedback")
def feedback(b: FeedbackBody):
    try:
        if index._engine is not None:
            with index._engine.begin() as conn:
                conn.execute(text("""
                    CREATE TABLE IF NOT EXISTS chat_feedback (
                        id BIGINT AUTO_INCREMENT PRIMARY KEY,
                        session_id VARCHAR(64) NOT NULL,
                        faq_id VARCHAR(64) NULL,
                        helpful TINYINT(1) NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
                """))
                conn.execute(
                    text("INSERT INTO chat_feedback(session_id, faq_id, helpful) VALUES(:sid, :fid, :h)"),
                    {"sid": b.session_id, "fid": b.faq_id, "h": 1 if b.helpful else 0}
                )
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class EscalateBody(BaseModel):
    session_id: str
    user_query: str
    contact_email: str

@app.post("/escalate")
def escalate(b: EscalateBody):
    try:
        if index._engine is None:
            raise RuntimeError("MySQL not configured")
        with index._engine.begin() as conn:
            conn.execute(
                text("""
                    INSERT INTO unresolved_queries (session_id, user_query, contact_email)
                    VALUES (:sid, :uq, :em)
                """),
                {"sid": b.session_id, "uq": b.user_query, "em": b.contact_email}
            )
        # Optional: call a WP webhook to notify admin here
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
