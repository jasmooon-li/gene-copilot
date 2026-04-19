from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.llm_factory import get_chat_llm
from src.state import GraphState


def _llm():
    return get_chat_llm(temperature=0)


def _format_docs(docs: list) -> str:
    lines = []
    for i, d in enumerate(docs or [], 1):
        if isinstance(d, dict) and d.get("error"):
            lines.append(f"[{i}] 检索错误: {d.get('error')}")
            continue
        body = (d.get("content") if isinstance(d, dict) else str(d)) or ""
        lines.append(f"[{i}] {body[:1500]}")
    return "\n\n".join(lines) if lines else "(无文献片段)"


def reviewer_node(state: GraphState) -> Dict[str, Any]:
    """对比初稿与文献片段；通过则仅输出 APPROVE。"""
    system = SystemMessage(
        content=(
            "你是严苛的学术审稿人。严格对比【初稿】与【原始文献片段】。"
            "若初稿存在无文献依据的推断或事实错误，说明问题与修改建议。"
            "若初稿在引用范围内且无明显幻觉，请仅输出一行：APPROVE（不要其它文字）。"
        )
    )
    human = HumanMessage(
        content=(
            f"初稿：\n{state.get('draft_report') or ''}\n\n"
            f"文献片段：\n{_format_docs(state.get('retrieved_docs') or [])}"
        )
    )
    resp: AIMessage = _llm().invoke([system, human])
    feedback = (resp.content or "").strip()
    return {"feedback": feedback, "messages": [AIMessage(content=f"[Reviewer] {feedback[:500]}")]}
