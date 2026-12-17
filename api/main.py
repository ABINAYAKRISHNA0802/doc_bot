import os
import sys
import warnings
from contextlib import asynccontextmanager

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=DeprecationWarning)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS

from ingestion.web_loader import load_page, chunk_documents
from ingestion.vectorstore import build_index
from retrieval.rag import answer, rewrite_question

load_dotenv()

# In-memory store: maps URL -> FAISS index
# Note: index is lost on server restart — use persistent storage for production
index_store: dict[str, FAISS] = {}
_llm: ChatGroq | None = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        _llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key, temperature=0)
    return _llm


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_llm()
        print("[INFO] LLM ready.")
    except RuntimeError as e:
        print(f"[WARNING] {e}")
    yield


app = FastAPI(
    title="Web RAG API",
    description="Index any webpage and ask questions about its content.",
    version="1.0.0",
    lifespan=lifespan,
)


class IndexRequest(BaseModel):
    url: HttpUrl


class IndexResponse(BaseModel):
    message: str
    url: str
    chunks_indexed: int


class AskRequest(BaseModel):
    url: HttpUrl
    question: str
    chat_history: list[dict] = []


class SourceDoc(BaseModel):
    source_url: str
    preview: str


class AskResponse(BaseModel):
    question: str
    rewritten_question: str
    answer: str
    sources: list[SourceDoc]


@app.get("/")
async def root():
    return {"status": "ok", "message": "Web RAG API is running."}


@app.get("/indexes")
async def list_indexes():
    return {"indexed_urls": list(index_store.keys()), "count": len(index_store)}


@app.post("/index", response_model=IndexResponse)
async def index_url(req: IndexRequest):
    url_str = str(req.url)
    try:
        docs = load_page(url_str)
        if not docs or not docs[0].page_content.strip():
            raise HTTPException(status_code=422, detail=f"No readable text found at '{url_str}'.")

        chunks = chunk_documents(docs)
        index_store[url_str] = build_index(chunks)

        return IndexResponse(message="Index created.", url=url_str, chunks_indexed=len(chunks))

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        err = str(e)
        if "timed out" in err.lower():
            raise HTTPException(status_code=504, detail=f"Timeout fetching '{url_str}'.")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {err}")


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    url_str = str(req.url)

    if url_str not in index_store:
        raise HTTPException(status_code=404, detail=f"'{url_str}' not indexed. Call POST /index first.")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        llm = get_llm()
        standalone_q = rewrite_question(req.question, req.chat_history, llm) if req.chat_history else req.question
        answer_text, source_docs = answer(index_store[url_str], standalone_q, llm)

        sources = [
            SourceDoc(
                source_url=d.metadata.get("source", "unknown"),
                preview=d.page_content[:300].replace("\n", " "),
            )
            for d in source_docs
        ]

        return AskResponse(
            question=req.question,
            rewritten_question=standalone_q,
            answer=answer_text,
            sources=sources,
        )

    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Answer generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
