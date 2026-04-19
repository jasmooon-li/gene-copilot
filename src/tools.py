from typing import Any, Dict, List

import requests
from langchain_core.tools import tool

from src.rag_pipeline import retrieve_with_rerank


MOCK_API_BASE_URL = "http://127.0.0.1:8000"


@tool
def predict_expression_tool(sequence: str) -> Dict[str, Any]:
    """传入基因碱基序列，调用外部基因模型 API，返回表达量预测与风险等级。"""
    payload = {"sequence": sequence}
    try:
        response = requests.post(
            f"{MOCK_API_BASE_URL}/predict",
            json=payload,
            timeout=15,
        )
    except requests.RequestException as exc:
        return {"error": f"Failed to call prediction API: {exc}"}

    if response.status_code != 200:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        return {"error": f"Prediction API error ({response.status_code}): {detail}"}

    return response.json()


@tool
def search_literature_tool(query: str) -> List[Dict[str, Any]]:
    """传入医学/生物学问题，在本地文献库检索并返回高相关文献片段。"""
    return retrieve_with_rerank(query=query, top_k_recall=10, top_k_final=3)
