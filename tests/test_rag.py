import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag_pipeline import ingest_papers, retrieve_with_rerank


def main() -> None:
    n = ingest_papers()
    print("ingested_chunks:", n, flush=True)

    res = retrieve_with_rerank("gene expression and promoter activity")
    print("retrieved:", len(res), flush=True)

    for i, item in enumerate(res, 1):
        print(f"\n--- Top {i} ---", flush=True)
        print("score:", item["score"], flush=True)
        print("metadata:", item["metadata"], flush=True)
        preview = item["content"][:180].replace("\n", " ")
        print("content_preview:", preview, flush=True)


if __name__ == "__main__":
    main()
from src.rag_pipeline import ingest_papers, retrieve_with_rerank
n = ingest_papers()
print("ingested_chunks:", n)
res = retrieve_with_rerank("gene expression and promoter activity")
print("retrieved:", len(res))
for i, item in enumerate(res, 1):
    print(f"\n--- Top {i} ---")
    print("score:", item["score"])
    print("metadata:", item["metadata"])
    print("content_preview:", item["content"][:180].replace("\n", " "))