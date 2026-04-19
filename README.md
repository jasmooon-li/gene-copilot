# Gene-Copilot

基于 **LangGraph** 的多智能体科研辅助原型：接收自然语言问题（可附带 DNA 序列），调用 **Mock 基因表达预测 API**，在本地 PDF 上做 **RAG + CrossEncoder 重排**检索，经 **撰写 → 审稿 → 可选修订** 后输出带引用依据的报告草稿。

更完整的产品与模块说明见仓库内 [`design.md`](design.md)。

---

## 功能概览

| 模块 | 作用 |
|------|------|
| `mock_api/` | FastAPI 模拟下游预测服务：`/predict`、`/health` |
| `src/rag_pipeline.py` | PDF 切块入库（Chroma）、向量召回 Top10 + 重排 Top3 |
| `src/tools.py` | LangChain `@tool`：预测 API、文献检索 |
| `src/agents/` | Researcher / Generator / Reviewer 三个节点逻辑 |
| `src/llm_factory.py` | 统一从环境变量构造 OpenAI 兼容 Chat 模型（`API_KEY` / `MODEL` / `LLM_PROVIDER` 等） |
| `src/workflow.py` | LangGraph 状态图与条件边（审稿不通过则回退重写，有次数上限） |
| `app.py` | Streamlit 前端：论文向量化按钮 + 一键跑通工作流 |

---

## 环境要求

- Python **3.10+**
- 可访问 **大模型 HTTP API**（OpenAI 官方或任意 **OpenAI 兼容** 端点，通过 `.env` 统一配置，见下文）
- 首次运行 RAG 时需能访问 **Hugging Face** 以下载嵌入与重排模型（网络不稳时可配置镜像或离线缓存，见下文）

---

## 安装

```bash
cd gene-copilot-alphagenome-based
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 配置（`.env`）

在项目根目录创建 `.env`（已被 `.gitignore` 忽略）。

### 大模型（统一环境变量）

业务代码只通过 [`src/llm_factory.py`](src/llm_factory.py) 创建 `ChatOpenAI`，**不区分厂商使用同一套变量名**，避免 `OPENAI_*`、`DASHSCOPE_*` 混用。

| 变量 | 必填 | 说明 |
|------|------|------|
| **`API_KEY`** | 是 | 当前所选厂商的 API 密钥（OpenAI、阿里云百炼、自建网关均用此名）。 |
| **`MODEL`** | 否 | 模型 ID；不设时按 `LLM_PROVIDER` 使用默认：`openai` / `custom` 默认为 `gpt-4o-mini`，`dashscope` 默认为 `qwen-plus`。 |
| **`LLM_PROVIDER`** | 否 | `openai`（默认）\|`dashscope`\|`custom`。决定默认 `BASE_URL` 行为（见下）。 |
| **`BASE_URL`** | 视情况 | OpenAI 兼容 API 根地址。**`custom` 必填**；`openai` 不设则走 **OpenAI 官方**；若填写（如 OpenRouter）则走该网关；`dashscope` 不设则走百炼默认地址。 |
| **`ENABLE_THINKING`** | 否 | 设为 `true`/`1`/`yes`/`on` 时，仅在 `dashscope` 下向请求体注入 `enable_thinking`（百炼深度思考）。 |
| **`EXTRA_BODY_JSON`** | 否 | JSON 对象字符串，合并进请求的 `extra_body`（各厂商私有参数）。 |
| **`LLM_HTTP_PROXY`** | 否 | 出站代理 URL（如 `http://127.0.0.1:7890`）。**未设置时**仍会依次读取 `OPENAI_PROXY`、`HTTPS_PROXY`、`HTTP_PROXY`、`ALL_PROXY`（与终端/系统习惯一致）。 |
| **`LLM_TIMEOUT`** | 否 | 请求超时（秒，浮点）。配置了非官方 `BASE_URL` 且未设置本项时，工厂内默认 **120** 秒。 |
| **`LLM_FORCE_ENV_PROXY`** | 否 | 设为 `true` 时强制走「可识别系统代理」的 httpx 栈（极少需要）。 |
| **`LLM_MAX_RETRIES`** | 否 | 失败自动重试次数（整数）。 |

三个 LLM 节点（Researcher / Generator / Reviewer）共用上述配置；**temperature** 仍在各 agent 内固定（研究/审稿偏稳，生成略高），与厂商无关。

**示例 1：OpenAI 官方**

```bash
API_KEY=sk-...
MODEL=gpt-4o-mini
# LLM_PROVIDER 可省略，默认 openai
```

**示例 2：阿里云百炼（OpenAI 兼容模式）**

```bash
LLM_PROVIDER=dashscope
API_KEY=sk-...          # 百炼控制台 API Key
MODEL=qwen-plus         # 或 qwen3.6-plus 等，按控制台实际模型名填写
ENABLE_THINKING=true    # 需要深度思考时打开；不需要可删
```

**示例 3：任意自建 / 第三方兼容网关**

```bash
LLM_PROVIDER=custom
API_KEY=...
BASE_URL=https://your-gateway/v1
MODEL=your-model-id
```

**示例 4：OpenRouter**（[OpenAI 兼容接口](https://openrouter.ai/docs/quickstart)，无需改代码）

保持默认 **`LLM_PROVIDER=openai`**（可省略），只改密钥、网关和模型名即可：

```bash
API_KEY=sk-or-v1-...                    # OpenRouter 控制台创建的 Key
BASE_URL=https://openrouter.ai/api/v1
MODEL=openai/gpt-4o-mini               # 或 anthropic/claude-3.5-sonnet 等，见 OpenRouter 模型列表
# LLM_PROVIDER 不写即可（等同 openai）
# 若报 Connection error，见下方「连接失败排查」，通常需要代理：
# LLM_HTTP_PROXY=http://127.0.0.1:7890
```

说明：Researcher 节点会走 **Tool Calling**，请选 OpenRouter 上标注支持 tools / function calling 的模型，否则可能报错。

也可写成 `LLM_PROVIDER=custom` + 同上三变量，效果一致。

#### 连接失败排查（`APIConnectionError` / Connection error）

含义是 **本机到 `BASE_URL` 的 HTTPS 连接没建起来**（还没到鉴权或业务逻辑），常见原因与处理：

1. **网络访问不到 OpenRouter**：需 **VPN / 代理**。在 **`.env` 里**写 `LLM_HTTP_PROXY=http://127.0.0.1:7890`（端口与 Clash「HTTP 代理」一致；若只用 SOCKS，需 `socks5://...` 并安装 `httpx[socks]`），或写 **`HTTPS_PROXY`** / **`ALL_PROXY`**（项目会读取）。改完 **请重启 Streamlit 进程**（热重载不一定重读环境）。
2. **`BASE_URL` 写错**：须为 **`https://openrouter.ai/api/v1`**（`https`、无多余路径、一般**不要**末尾再拼 `/chat/completions`）。
3. **本机自测**：在同一台机器终端执行（把密钥换成你的）：
   ```bash
   curl -sS -o /dev/null -w "%{http_code}\n" \
     https://openrouter.ai/api/v1/models \
     -H "Authorization: Bearer $API_KEY"
   ```
   若这里也超时或失败，说明是网络/代理问题，与应用代码无关。
4. **仍失败**：在终端用 **同一 `.env` 或同一代理** 跑 `curl` 若也不通，则问题在系统网络/代理，不在本仓库；若 `curl` 通而应用不通，把 Clash 的 **HTTP 代理端口**（非 mixed 混淆项）写进 `LLM_HTTP_PROXY` 再试。

---

### 其它（RAG / Hugging Face）

嵌入与重排默认从 **Hugging Face Hub** 拉取（`BAAI/bge-small-en-v1.5`、`cross-encoder/ms-marco-MiniLM-L-6-v2`），与 OpenRouter 无关。

| 变量 | 说明 |
|------|------|
| **`HF_EMBEDDING_MODEL_PATH`** | 可选。指向**本机目录**（须含 `config.json`）时优先于 Hub；路径可相对项目根。**未设置**且存在默认目录 `models/bge_model/AI-ModelScope/bge-small-en-v1___5`（如 ModelScope `snapshot_download` 布局）时，会自动用作嵌入模型，无需访问 huggingface.co。 |
| **`HF_RERANK_MODEL_PATH`** | 可选。同上；**未设置**且存在 `models/ms-marco-MiniLM-L6-v2` 或 `models/ms-marco-MiniLM-L-6-v2`（含 `config.json`）时自动用作重排模型。嵌入与重排**均为**本地时，项目会默认 `HF_HUB_OFFLINE=1`。 |
| **`HF_ENDPOINT`** | 镜像，如 `https://hf-mirror.com`。 |
| **`HF_HUB_OFFLINE`** | 设为 `1` 时仅用本机 Hub 缓存（需已下载过）。 |
| **`HF_HUB_DOWNLOAD_TIMEOUT`** | Hub 请求超时（秒）；有代理时项目会默认 120，可自行加大。 |

- 若已配置 **`HTTP_PROXY` / `HTTPS_PROXY`**，Hub 请求也会走代理；仍超时见上表镜像 / 超时 / 本地路径。

#### 把模型下载到本地（推荐离线或 Hub 不可达时）

在一台**能访问 Hub 或镜像**的机器上安装 CLI：`pip install -U "huggingface_hub[cli]"`，然后在项目外任选目录执行：

```bash
huggingface-cli download BAAI/bge-small-en-v1.5 --local-dir /path/to/bge-small-en-v1.5
huggingface-cli download cross-encoder/ms-marco-MiniLM-L-6-v2 --local-dir /path/to/ms-marco-MiniLM-L-6-v2
```

把目录拷到本机后，在 `.env` 中写（示例为相对项目根）；**嵌入**若已放在 `models/bge_model/AI-ModelScope/bge-small-en-v1___5`，可省略 `HF_EMBEDDING_MODEL_PATH`。

```bash
HF_EMBEDDING_MODEL_PATH=models/bge-small-en-v1.5
HF_RERANK_MODEL_PATH=models/ms-marco-MiniLM-L-6-v2
HF_HUB_OFFLINE=1
```

不设 `HF_EMBEDDING_MODEL_PATH` / `HF_RERANK_MODEL_PATH` 时，若默认目录下已有嵌入与重排模型，则**两者都走本地**并自动 `HF_HUB_OFFLINE=1`；仅一侧有本地目录则只该侧免 Hub，另一侧仍可能联网。

不设 `HF_*_MODEL_PATH` 时，模型也会缓存在默认目录（多为 `~/.cache/huggingface/hub`）；同一台机器曾成功下载过，可直接试 **`HF_HUB_OFFLINE=1`** 不再发起网络请求。

#### 日志里「Retry 1/5」反复出现？

这是 **`huggingface_hub` 的正常行为**：每个**独立 HTTP 请求**（例如不同文件的 `HEAD`/`GET`）各自最多重试约 5 次；拉一个模型会请求很多文件，所以你会看到多轮「从 1/5 再数一遍」，**不是**无限重试卡死。流式下载中途若收到过数据，库还会**重置**该次下载的重试计数。若最终仍失败，最后会抛出异常或在工作流里返回带 `hint` 的错误。

改完 Hub 相关变量请 **重启 Streamlit**，以便首次导入 `huggingface_hub` 时读到环境变量。

Mock 预测服务地址默认 **`http://127.0.0.1:8000`**，见 `src/tools.py` 中的 `MOCK_API_BASE_URL`。

---

## 数据与向量库

- 将待检索的 PDF 放入 **`data/papers/`**（目录已在 `.gitignore` 中忽略，避免把论文提交进 Git）。
- 向量持久化目录：**`vector_store/`**（同样建议不提交；已在 `.gitignore`）。
- 在 Streamlit 侧栏点击「初始化：向量化…」，或代码中调用 `src.rag_pipeline.ingest_papers()`。

---

## 运行方式

### 1. 启动 Mock 预测 API（推荐另开终端）

```bash
uvicorn mock_api.main:app --reload --port 8000
```

### 2. 启动 Web 界面

```bash
streamlit run app.py
```

在页面中先（按需）做向量化，再输入问题并点击「运行工作流」。需已配置 **`API_KEY`**（见上文「大模型」表）。

### 3. 本地脚本/测试

```bash
python tests/test_rag.py      # RAG 入库 + 检索冒烟
python tests/test_tools.py    # 工具层：预测 API + 文献检索（需 Mock API 与向量库就绪）
```

---

## 工作流（LangGraph）

```text
START → researcher → generator → reviewer → [条件]
  · 审稿输出为 APPROVE（或等价）→ finalize → END（`final_report` = 当前草稿）
  · 未通过且 revision 未超限 → bump_revision → 回到 generator
  · `revision_number > 2` 时强制结束，避免死循环
```

全局状态定义见 **`src/state.py`**（`GraphState`）。

---

## RAG 与模型

- **向量嵌入**：`BAAI/bge-small-en-v1.5`（`src/rag_pipeline.py`）
- **重排**：`cross-encoder/ms-marco-MiniLM-L-6-v2`
- **向量库**：Chroma，经 **`langchain-chroma`** 集成

若拉取模型失败，多为网络/SSL；可设置 `HF_ENDPOINT` 或先在有网环境缓存后使用 `HF_HUB_OFFLINE=1`（由 `huggingface_hub` 读取环境变量）。

---

## 仓库结构（摘要）

```text
mock_api/main.py       # FastAPI Mock
src/
  state.py             # LangGraph 状态
  tools.py             # 工具定义
  rag_pipeline.py      # 解析、入库、检索+重排
  agents/              # 三节点实现
  llm_factory.py       # 大模型环境变量与 ChatOpenAI 工厂
  workflow.py          # 图装配与 run_workflow
app.py                 # Streamlit 入口
tests/                 # 冒烟脚本
data/papers/           # 本地 PDF（自备）
vector_store/          # Chroma 数据（生成）
```

---

## 文档与计划

- [`design.md`](design.md)：设计与接口约定  
- [`plan.md`](plan.md)：学习与落地节奏参考  

---

## 许可证

若对外发布请自行补充 LICENSE；当前仓库未默认附带许可证文件。
