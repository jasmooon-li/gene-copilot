import json
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.llm_factory import get_chat_llm
from src.state import GraphState


def _llm():
    return get_chat_llm(temperature=0.2)


def _format_docs(docs: list) -> str:
    lines = []
    for i, d in enumerate(docs or [], 1):
        if isinstance(d, dict) and d.get("error"):
            lines.append(f"[{i}] 检索错误: {d.get('error')}")
            continue
        meta = d.get("metadata", {}) if isinstance(d, dict) else {}
        src = meta.get("source", meta.get("title", "unknown"))
        title = meta.get("title", "")
        body = (d.get("content") if isinstance(d, dict) else str(d)) or ""
        lines.append(f"[{i}] 来源: {src} | 标题: {title}\n{body[:1200]}")
    return "\n\n---\n\n".join(lines) if lines else "(无检索片段)"


def generator_node(state: GraphState) -> Dict[str, Any]:
    """根据预测与文献撰写初稿；若有审稿意见则据此修改。"""
    system = SystemMessage(
        content=(
            "你是医学报告撰写专家。仅依据【模型预测结果】与【文献片段】撰写分析报告初稿，"
            "结构清晰，并在正文中标明引用对应的片段编号（如 [1]）。"
            "禁止编造文献未支持的具体结论。"
        )
    )
    parts = [
        f"用户问题：{state['user_query']}",
        f"基因序列：{state.get('gene_sequence') or '未提供'}",
        f"预测结果：{json.dumps(state.get('prediction_result') or {}, ensure_ascii=False)}",
        f"文献片段：\n{_format_docs(state.get('retrieved_docs') or [])}",
    ]
    rev = state.get("revision_number") or 0
    fb = (state.get("feedback") or "").strip()
    if rev > 0 and fb and fb != "APPROVE":
        parts.append(f"审稿意见（请逐条回应并修订）：\n{fb}")

    human = HumanMessage(content="\n\n".join(parts))
    resp: AIMessage = _llm().invoke([system, human])
    text = (resp.content or "").strip()
    return {"draft_report": text, "messages": [AIMessage(content=f"[Generator] 已生成/修订报告草稿（{len(text)} 字）。")]}
