# DevPilot · 基于 LangGraph 与多 MCP 协议的 SRE 智能排障工作台

DevPilot 是一个面向运维与故障排查场景的全栈 AI Agent 工作台。项目将 **Hybrid RAG（向量语义 + BM25 关键词 + RRF 融合）** 与 **多 MCP Server（系统日志探针 + 业务数据库探针）** 接入 **LangGraph 有状态编排引擎**，支持在执行数据库高危写操作前触发 **Human-in-the-loop（人工审批中断）**，并通过 **FastAPI + SSE** 实现推理轨迹与审批卡片的网页端实时交互。

---

## 核心架构与工作流

```mermaid
flowchart TD
    User([Web 工作台 / 用户排障指令]) -->|POST /api/chat/stream| API[FastAPI SSE 流式网关]
    API --> Graph[LangGraph 状态机 StateGraph]
    
    subgraph AgentLoop [有状态推理与取证闭环]
        Graph --> AgentNode[agent 节点: 规划与证据评估]
        AgentNode -->|只读取证| SafeTools[safe_tools 节点]
        AgentNode -->|高危写入| HITL{interrupt_before 审批断点}
        AgentNode -->|证据齐备| EndNode([END: 输出联合诊断报告])
        
        SafeTools -->|stdio| LogMCP[MCP Server 1: 系统日志检索]
        SafeTools -->|stdio| DBReadMCP[MCP Server 2: SQLite 只读查询]
        SafeTools -->|本地检索| RAG[Hybrid RAG: Vector + BM25 + RRF]
        
        LogMCP & DBReadMCP & RAG --> AgentNode
        
        HITL -->|管理员批准 POST /approve| SensitiveTools[sensitive_tools: 执行带 WHERE 的 UPDATE]
        HITL -->|管理员拒绝 POST /approve| RejectState[aupdate_state 注入拒绝回执]
        SensitiveTools & RejectState --> AgentNode
    end
```

---

## 核心特性

1. **双路混合检索与防幻觉（Hybrid RAG）**
   * 并行结合阿里云百炼 `text-embedding-v3` 稠密向量检索与 `BM25Okapi` 稀疏关键词检索，通过 **RRF（倒数排序融合）** 消除异构分数量纲差异，兼顾口语症状理解与精确报错码（如 `Error 1045`、`OOM`）召回。
2. **多 MCP 进程解耦与读写权限隔离**
   * 基于 MCP 协议（`stdio` 传输通道）将日志分析与数据库访问拆分为独立子进程，动态解析工具 `inputSchema` 生成 Pydantic 校验模型。
   * 数据库工具层实施读写分离与 SQL 语法白名单拦截（仅放行 `SELECT` 及带 `WHERE` 条件的 `UPDATE`），拦截多语句分号与全表误修改。
3. **可控状态机与人工审批（Human-in-the-loop）**
   * 基于 LangGraph `MemorySaver` 检查点与 `interrupt_before` 机制，在模型发起数据库写入请求时自动冻结状态快照并保存 `thread_id`。
   * 管理员可在前端网页审批弹窗中点击**批准**（从断点无缝恢复写入）或**拒绝**（注入拒绝回执并安全回退至诊断总结）；内置最大推理步数熔断保护与工具异常自愈回传。
4. **全栈流式交互体验**
   * 使用 FastAPI `lifespan` 与 `AsyncExitStack` 统一托管多 MCP 子进程生命周期，通过双 SSE 接口实时推送模型推理步骤、工具返回日志与交互式审批卡片。

---

## 目录结构

```text
devpilot/
├── data/                   # 运维规范手册 (manual.txt)、运行日志 (system.log) 与 SQLite 业务库
├── servers/                # 独立 MCP 服务端 (log_server.py, db_server.py)
├── static/                 # 极简纸感前端工作台 (index.html)
├── legacy_steps/           # 阶段性原型脚本归档 (RAG MVP / 单 MCP / CLI 状态机)
├── main.py                 # FastAPI + LangGraph 主控服务端
├── requirements.txt        # 项目依赖清单
└── .env.example            # 环境变量配置模板
```

---

## 快速启动

### 1. 环境准备（Windows / Linux / macOS）
推荐使用 **64 位 Python 3.12 或 3.13**：

```bash
# 创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell 激活：
.venv\Scripts\activate
# Linux / macOS 激活：
# source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置模型密钥
复制环境变量模板并填入你的兼容 OpenAI 格式的大模型密钥（默认适配阿里云百炼 DashScope）：

```bash
cp .env.example .env
```

编辑 `.env` 文件：
```env
API_KEY=sk-你的真实密钥
BASE_URL=[https://dashscope.aliyuncs.com/compatible-mode/v1](https://dashscope.aliyuncs.com/compatible-mode/v1)
CHAT_MODEL=qwen-plus
EMBEDDING_MODEL=text-embedding-v3
```

### 3. 启动工作台服务

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

服务启动后，在浏览器访问 **`http://127.0.0.1:8000`** 即可进入排障工作台。

---

## 功能演示场景

启动网页后，可直接点击页面顶部的预设场景进行验证：

* **场景一（完整排障 + 数据库受控修复）**：输入 *“排查最近数据库报错的原因，查询业务库里的配置状态和受影响订单，并帮我把 mysql_prod 的 password_sync_status 修复为 SYNCED”*。系统将自动依次调用日志检索、手册 RAG、数据库只读查询，并在发起 `UPDATE` 时弹出橙色人工审批卡片等待确认。
* **场景二（纯只读联合诊断）**：输入 *“帮我查一下最近系统日志里的所有 ERROR，并给出运维手册处理建议”*，系统自动完成多源取证并输出结构化诊断报告。

---

## 技术栈

* **编排与协议**：LangGraph、LangChain Core、Model Context Protocol (`mcp<2`)
* **检索引擎**：OpenAI SDK (`text-embedding-v3`)、`rank-bm25`、RRF 融合算法
* **后端与存储**：FastAPI、Uvicorn、SSE (`StreamingResponse`)、SQLite3
* **前端界面**：原生 HTML5 / CSS3 / JavaScript（Fetch Streams API）