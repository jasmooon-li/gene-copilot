import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from src.llm_factory import is_llm_credentials_configured
from src.rag_pipeline import ingest_papers
from src.workflow import get_compiled_workflow

load_dotenv(Path(__file__).resolve().parent / ".env")

st.set_page_config(page_title="Gene-Copilot", layout="wide")

st.sidebar.markdown("### Gene-Copilot")
st.sidebar.markdown(
    "多智能体流程：**Researcher**（工具：预测 API + RAG）→ **Generator** → **Reviewer**（未通过则修订，最多约三轮）。"
)

if st.sidebar.button("初始化：向量化 data/papers 下的 PDF"):
    with st.spinner("正在解析 PDF 并写入向量库…"):
        n = ingest_papers()
    st.sidebar.success(f"本次写入 chunk 数：{n}")

user_text = st.text_area("输入科研问题（可附带 ATCG 序列）", height=160, placeholder="例如：请分析序列 ATCGATCG… 的表达风险并引用文献。")
run = st.button("运行工作流", type="primary")

if run:
    if not user_text.strip():
        st.warning("请先输入问题。")
    elif not is_llm_credentials_configured():
        st.error("未检测到 API_KEY，请在 .env 或环境中配置（所有厂商统一使用该变量名）。")
    else:
        app = get_compiled_workflow()
        initial = {
            "messages": [HumanMessage(content=user_text.strip())],
            "user_query": user_text.strip(),
            "gene_sequence": "",
            "prediction_result": {},
            "retrieved_docs": [],
            "draft_report": "",
            "final_report": "",
            "feedback": "",
            "revision_number": 0,
        }
        progress = st.status("运行中…", expanded=True)
        result = initial
        try:
            for step, state in enumerate(app.stream(initial, stream_mode="values"), start=1):
                result = state
                progress.write(f"步骤 **{step}** 完成（状态已更新）")
        except Exception as exc:
            progress.update(label="出错", state="error")
            st.exception(exc)
        else:
            progress.update(label="完成", state="complete")
            st.subheader("最终报告")
            st.markdown(result.get("final_report") or result.get("draft_report") or "（无输出）")
            with st.expander("调试：预测与检索"):
                st.json(
                    {
                        "gene_sequence": result.get("gene_sequence"),
                        "prediction_result": result.get("prediction_result"),
                        "retrieved_docs_count": len(result.get("retrieved_docs") or []),
                        "feedback": result.get("feedback"),
                        "revision_number": result.get("revision_number"),
                    }
                )
