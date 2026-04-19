from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

# 必须在任何 huggingface_hub / sentence_transformers 导入之前加载 .env 并设置 Hub 变量，
# 否则 HF_HUB_DOWNLOAD_TIMEOUT、HF_ENDPOINT 等在 constants 里已固定为默认值。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

import os

# 项目内常见目录（与 HF_*_MODEL_PATH 二选一；不设 env 且目录有效时自动探测）
_DEFAULT_LOCAL_EMBEDDING_CANDIDATES = (
    PROJECT_ROOT / "models/bge_model/AI-ModelScope/bge-small-en-v1___5",
)
_DEFAULT_LOCAL_RERANK_CANDIDATES = (
    PROJECT_ROOT / "models/ms-marco-MiniLM-L6-v2",
    PROJECT_ROOT / "models/ms-marco-MiniLM-L-6-v2",
)


def _path_under_project(raw: str) -> Path:
    """将 .env 或调用方给出的路径解析为绝对路径（相对路径相对项目根）。"""
    p = Path(raw.strip())
    return (PROJECT_ROOT / p).resolve() if not p.is_absolute() else p.resolve()


def _is_sentence_transformers_model_dir(path: Path) -> bool:
    """sentence-transformers / CrossEncoder 加载本地目录至少需要 config.json。"""
    return path.is_dir() and (path / "config.json").is_file()


def _configure_hf_hub_env() -> None:
    """代理环境下 Hub 默认 10s 易超时；国内直连 hub 常失败时可配合 HF_ENDPOINT 镜像。"""
    proxy_on = any(
        (os.getenv(k) or "").strip()
        for k in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "LLM_HTTP_PROXY",
            "OPENAI_PROXY",
        )
    )
    if proxy_on:
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")


def _will_use_local_embedding_before_hf_import() -> bool:
    """在 import huggingface_hub 之前判断嵌入是否走本地目录，以便设置 HF_HUB_OFFLINE。"""
    raw = (os.getenv("HF_EMBEDDING_MODEL_PATH") or "").strip()
    if raw:
        try:
            return _is_sentence_transformers_model_dir(_path_under_project(raw))
        except OSError:
            return False
    for c in _DEFAULT_LOCAL_EMBEDDING_CANDIDATES:
        if _is_sentence_transformers_model_dir(c):
            return True
    return False


def _will_use_local_rerank_before_hf_import() -> bool:
    raw = (os.getenv("HF_RERANK_MODEL_PATH") or "").strip()
    if raw:
        try:
            return _is_sentence_transformers_model_dir(_path_under_project(raw))
        except OSError:
            return False
    for c in _DEFAULT_LOCAL_RERANK_CANDIDATES:
        if _is_sentence_transformers_model_dir(c):
            return True
    return False


def _apply_hub_offline_defaults() -> None:
    """嵌入与重排均为本地目录时默认 HF_HUB_OFFLINE=1；仅嵌入本地而重排仍走 Hub 时不设置，以免挡下载。"""
    if _will_use_local_embedding_before_hf_import() and _will_use_local_rerank_before_hf_import():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


_configure_hf_hub_env()
_apply_hub_offline_defaults()

# 以下 import 会间接触发 huggingface_hub.constants，须在上方完成 load_dotenv / Hub 环境变量。
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

PAPERS_DIR = PROJECT_ROOT / "data" / "papers"
VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"
COLLECTION_NAME = "gene_copilot_papers"

_DEFAULT_HUB_EMBEDDING = "BAAI/bge-small-en-v1.5"
_DEFAULT_HUB_RERANK = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_embeddings: HuggingFaceEmbeddings | None = None
_reranker: CrossEncoder | None = None


def _resolve_model_dir(
    *,
    env_var: str,
    default_hub_id: str,
    autodetect: tuple[Path, ...] = (),
) -> str:
    """解析模型位置：环境变量路径 > 自动探测目录 > Hub repo id。本地目录须含 config.json。"""
    candidates: list[Path] = []
    raw = (os.getenv(env_var) or "").strip()
    if raw:
        try:
            candidates.append(_path_under_project(raw))
        except OSError as exc:
            raise FileNotFoundError(f"{env_var}={raw!r} 路径无效：{exc}") from exc
    candidates.extend(autodetect)
    for path in candidates:
        if _is_sentence_transformers_model_dir(path):
            return str(path)
    if raw:
        raise FileNotFoundError(
            f"{env_var}={raw!r} 不是有效的 sentence-transformers 模型目录（需存在 config.json）。"
            f"删除该变量可使用 Hub：{default_hub_id}"
        )
    return default_hub_id


def _embedding_model_id() -> str:
    return _resolve_model_dir(
        env_var="HF_EMBEDDING_MODEL_PATH",
        default_hub_id=_DEFAULT_HUB_EMBEDDING,
        autodetect=_DEFAULT_LOCAL_EMBEDDING_CANDIDATES,
    )


def _rerank_model_id() -> str:
    return _resolve_model_dir(
        env_var="HF_RERANK_MODEL_PATH",
        default_hub_id=_DEFAULT_HUB_RERANK,
        autodetect=_DEFAULT_LOCAL_RERANK_CANDIDATES,
    )


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        # 离线仅用缓存：在 .env 中设置 HF_HUB_OFFLINE=1（由 huggingface_hub 识别）。
        # 本地目录：设置 HF_EMBEDDING_MODEL_PATH（无需联网）。
        # 勿向 SentenceTransformer 传 local_files_only：旧版 sentence-transformers 不支持该参数。
        _embeddings = HuggingFaceEmbeddings(model_name=_embedding_model_id())
    return _embeddings


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(_rerank_model_id())
    return _reranker


def _get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
        persist_directory=str(VECTOR_STORE_DIR),
    )


def ingest_papers() -> int:
    """Load PDFs from data/papers, chunk and persist into Chroma."""
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    pdf_paths = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdf_paths:
        return 0

    raw_docs = []
    for pdf_path in pdf_paths:
        loader = PyPDFLoader(str(pdf_path))
        raw_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = splitter.split_documents(raw_docs)
    if not split_docs:
        return 0

    vector_store = _get_vector_store()
    vector_store.add_documents(split_docs)
    return len(split_docs)


def retrieve_with_rerank(query: str, top_k_recall: int = 10, top_k_final: int = 3) -> List[Dict[str, Any]]:
    """
    First-stage retrieval from Chroma (Top-K), then CrossEncoder rerank, return final Top-N.
    """
    if not query or not query.strip():
        return []

    try:
        vector_store = _get_vector_store()
        recalled_docs = vector_store.similarity_search(query, k=top_k_recall)
    except Exception as exc:
        return [
            {
                "error": str(exc),
                "hint": (
                    "公开模型一般不需要 Hugging Face 登录。若出现 SSL/连接错误，多为代理、杀毒或公司网络拦截；"
                    "可在 .env 中设置 HF_ENDPOINT=https://hf-mirror.com，或设置 HF_EMBEDDING_MODEL_PATH 指向本地下载目录，"
                    "或使用 HF_HUB_OFFLINE=1 仅用缓存。使用 HTTP(S)_PROXY 时可将 HF_HUB_DOWNLOAD_TIMEOUT 加大（如 120）。"
                ),
                "content": "",
                "score": 0.0,
                "metadata": {},
            }
        ]

    if not recalled_docs:
        return []

    try:
        reranker = _get_reranker()
        pairs = [(query, doc.page_content) for doc in recalled_docs]
        scores = reranker.predict(pairs)
    except Exception as exc:
        return [
            {
                "error": str(exc),
                "hint": (
                    "CrossEncoder 同样需要访问 Hub 或本地目录；可设置 HF_RERANK_MODEL_PATH、HF_ENDPOINT 或 HF_HUB_OFFLINE=1。"
                ),
                "content": "",
                "score": 0.0,
                "metadata": {},
            }
        ]

    scored_docs = list(zip(recalled_docs, scores))
    scored_docs.sort(key=lambda item: float(item[1]), reverse=True)

    results: List[Dict[str, Any]] = []
    for doc, score in scored_docs[:top_k_final]:
        results.append(
            {
                "content": doc.page_content,
                "score": float(score),
                "metadata": doc.metadata,
            }
        )
    return results
