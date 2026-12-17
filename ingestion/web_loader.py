import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Tags that don't contain useful content
REMOVE_TAGS = ["script", "style", "nav", "footer", "header", "noscript"]


def load_page(url: str) -> list[Document]:
    return load_web_page(url)


def load_web_page(url: str) -> list[Document]:
    """
    Fetches a webpage and returns its cleaned text as a LangChain Document.
    Raises ValueError on HTTP errors, Timeout on slow responses.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise requests.exceptions.Timeout(f"Timeout: '{url}' did not respond within 10 seconds.")
    except requests.exceptions.HTTPError as e:
        status = e.response.status_code if e.response is not None else "?"
        raise ValueError(f"HTTP {status} error fetching '{url}': {e}")
    except requests.exceptions.RequestException as e:
        raise requests.exceptions.RequestException(f"Network error loading '{url}': {e}")

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in REMOVE_TAGS:
        for el in soup.find_all(tag):
            el.decompose()

    raw_text = soup.get_text(separator="\n")
    clean_text = "\n".join(line.strip() for line in raw_text.splitlines() if line.strip())

    if not clean_text:
        return []

    return [Document(page_content=clean_text, metadata={"source": url})]


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Splits documents into smaller chunks suitable for embedding and retrieval.
    Uses 500-char chunks with 50-char overlap to preserve context across boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(documents)
