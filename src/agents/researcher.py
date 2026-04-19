import json
import re
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.llm_factory import get_chat_llm
from src.state import GraphState
from src.tools import predict_expression_tool, search_literature_tool


def _llm():
    return get_chat_llm(temperature=0)


def researcher_node(state: GraphState) -> Dict[str, Any]:
    """提取序列（必要时）、调用预测与文献检索工具，写入 prediction_result / retrieved_docs。"""
    tools = [predict_expression_tool, search_literature_tool]
    llm = _llm().bind_tools(tools)

    system = SystemMessage(
        content=(
            "你是资深生物信息学家。从用户输入中提取基因碱基序列（仅 A/T/C/G），"
            "调用 predict_expression_tool 做表达量预测，再调用 search_literature_tool 检索与问题及预测相关的文献。"
            "必须先有合法序列再调用预测工具；检索 query 需结合用户问题与预测要点。"
        )
    )
    human = HumanMessage(
        content=f"用户原始问题：\n{state['user_query']}\n\n请完成工具调用并汇总硬数据。"
    )

    messages: List[Any] = [system, human]
    prediction_result: Dict[str, Any] = {}
    retrieved_docs: List[Dict[str, Any]] = []
    gene_sequence = (state.get("gene_sequence") or "").strip()

    for _ in range(12):
        ai: AIMessage = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for tc in ai.tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            if name == "predict_expression_tool":
                prediction_result = predict_expression_tool.invoke(args)
                seq = (args.get("sequence") or "").strip().upper()
                if seq and not gene_sequence:
                    gene_sequence = seq
            elif name == "search_literature_tool":
                retrieved_docs = search_literature_tool.invoke(args)
            else:
                err = {"error": f"unknown tool: {name}"}
                messages.append(
                    ToolMessage(
                        content=json.dumps(err, ensure_ascii=False),
                        tool_call_id=tc["id"],
                    )
                )
                continue
            payload = prediction_result if name == "predict_expression_tool" else retrieved_docs
            messages.append(
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False)[:12000],
                    tool_call_id=tc["id"],
                )
            )

    if not prediction_result:
        seq_match = re.findall(r"[ATCGatcg]{4,}", state["user_query"])
        if seq_match:
            gene_sequence = max(seq_match, key=len).upper()
            prediction_result = predict_expression_tool.invoke({"sequence": gene_sequence})

    if not retrieved_docs:
        q = state["user_query"]
        if prediction_result:
            q = f"{q}\n预测摘要: {json.dumps(prediction_result, ensure_ascii=False)[:500]}"
        retrieved_docs = search_literature_tool.invoke({"query": q})

    summary = HumanMessage(
        content=(
            f"研究阶段结束。序列={gene_sequence or '未提取'}；"
            f"预测={json.dumps(prediction_result, ensure_ascii=False)[:2000]}；"
            f"检索到 {len(retrieved_docs)} 条片段。"
        )
    )

    return {
        "gene_sequence": gene_sequence,
        "prediction_result": prediction_result or {},
        "retrieved_docs": retrieved_docs or [],
        "messages": [summary],
    }
