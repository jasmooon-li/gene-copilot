import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools import predict_expression_tool, search_literature_tool


def main() -> None:
    print("[1] Testing predict_expression_tool...")
    pred = predict_expression_tool.invoke({"sequence": "ATCGATCGATCG"})
    print(pred)

    print("\n[2] Testing search_literature_tool...")
    docs = search_literature_tool.invoke({"query": "EGFR mutation and gene expression"})
    print(f"retrieved: {len(docs)}")
    if docs and docs[0].get("error"):
        print("error:", docs[0].get("error"))
        print("hint:", docs[0].get("hint"))
    elif docs:
        print("top1_score:", docs[0].get("score"))
        print("top1_source:", docs[0].get("metadata", {}).get("source"))


if __name__ == "__main__":
    main()
