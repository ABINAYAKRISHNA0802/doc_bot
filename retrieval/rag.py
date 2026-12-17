from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a question rewriter. Given a conversation history and a follow-up question,
rewrite the follow-up question to be fully self-contained and standalone.
Replace all pronouns (it, that, this, etc.) with the actual subject from history.
If the question is already standalone, return it as-is.
Return ONLY the rewritten question. No explanation, no prefix, no quotes.""",
    ),
    (
        "human",
        """Conversation history:
{history}

Follow-up question: {question}

Standalone question:""",
    ),
])

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant. Answer the user's question using ONLY the context provided below.
Always respond in both English and Tamil — first give the answer in English, then provide the same answer in Tamil.
If the answer is not found in the context, respond with exactly:
"This information is not available on the website. / இந்த website-ல் அந்த தகவல் இல்லை."
Do not use any outside knowledge.

Context:
{context}""",
    ),
    ("human", "{question}"),
])

TOP_K = 4
HISTORY_WINDOW = 6


def rewrite_question(question: str, chat_history: list[dict], llm: BaseLanguageModel) -> str:
    """
    Rewrites a follow-up question into a standalone question using chat history.
    This handles pronoun references like 'it', 'that', 'they' before retrieval.
    """
    if not chat_history:
        return question

    recent = chat_history[-HISTORY_WINDOW:]
    history_str = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent
    )

    prompt = REWRITE_PROMPT.invoke({"history": history_str, "question": question})
    response = llm.invoke(prompt)
    rewritten = response.content.strip()

    return rewritten if rewritten else question


def answer(index: FAISS, question: str, llm: BaseLanguageModel) -> tuple[str, list[Document]]:
    """
    Retrieves relevant chunks from the FAISS index and generates an answer using the LLM.
    Returns the answer text and the source documents used.
    """
    docs = index.similarity_search(question, k=TOP_K)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = RAG_PROMPT.invoke({"context": context, "question": question})
    response = llm.invoke(prompt)

    return response.content, docs
