from contextlib import AsyncExitStack, asynccontextmanager
import json
import math
import os
import re
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI
from pydantic import BaseModel, Field, create_model
from rank_bm25 import BM25Okapi

load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENSITIVE_TOOLS = {"execute_db_remediation"}

emb_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
llm = ChatOpenAI(api_key=API_KEY, base_url=BASE_URL, model=CHAT_MODEL, temperature=0)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fa5]", text.lower())


def get_embedding(text: str) -> list[float]:
    resp = emb_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot / norm if norm else 0.0


with open(os.path.join(BASE_DIR, "data", "manual.txt"), "r", encoding="utf-8") as f:
    CHUNKS = [p.strip() for p in f.read().split("\n\n") if p.strip()]

CHUNK_VECTORS = [get_embedding(c) for c in CHUNKS]
BM25_INDEX = BM25Okapi([tokenize(c) for c in CHUNKS])


@tool
def search_ops_manual(query: str) -> str:
    """检索本地运维规范手册（manual.txt），查找报错码对应的官方原因与处理规范。"""
    q_vec = get_embedding(query)
    vec_ranked = sorted(
        [(i, cosine_similarity(q_vec, v)) for i, v in enumerate(CHUNK_VECTORS)],
        key=lambda x: x[1],
        reverse=True,
    )
    bm25_ranked = sorted(
        enumerate(BM25_INDEX.get_scores(tokenize(query))),
        key=lambda x: x[1],
        reverse=True,
    )
    rrf = {}
    for rank, (idx, _) in enumerate(vec_ranked, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)
    for rank, (idx, _) in enumerate(bm25_ranked, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60 + rank)

    best_indices = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:2]]
    return "\n".join(f"- {CHUNKS[i]}" for i in best_indices)


def build_args_model(tool_name: str, input_schema: dict):
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    type_map = {"string": str, "integer": int, "number": float, "boolean": bool}
    fields = {}
    for prop_name, prop_info in properties.items():
        py_type = type_map.get(prop_info.get("type", "string"), str)
        desc = prop_info.get("description", "")
        if prop_name in required:
            fields[prop_name] = (py_type, Field(..., description=desc))
        else:
            fields[prop_name] = (py_type | None, Field(default=prop_info.get("default"), description=desc))
    return create_model(f"{tool_name}Args", **fields)


def wrap_mcp_tool(session: ClientSession, mcp_tool) -> StructuredTool:
    args_model = build_args_model(mcp_tool.name, mcp_tool.inputSchema)

    async def _call_mcp(**kwargs) -> str:
        clean_args = {k: v for k, v in kwargs.items() if v is not None}
        result = await session.call_tool(mcp_tool.name, arguments=clean_args)
        return result.content[0].text if result.content else "工具未返回内容"

    return StructuredTool.from_function(
        coroutine=_call_mcp,
        name=mcp_tool.name,
        description=mcp_tool.description or "",
        args_schema=args_model,
    )


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int


SYSTEM_PROMPT = SystemMessage(
    content=(
        "你是一名资深 SRE 智能排障与修复工作台（DevPilot）。请遵循以下工程规范：\n"
        "1. 先调用日志工具（search_error_logs / get_recent_logs）定位系统报错，再调用 search_ops_manual 查阅官方规范；\n"
        "2. 如需核实配置中心状态或受损订单，调用 query_business_db 执行 SELECT 只读查询；\n"
        "3. 只有当用户明确要求修复数据且证据充分时，才调用 execute_db_remediation 发起 UPDATE 修复请求（会自动触发人工审批）；\n"
        "4. 若人工审批拒绝了修复操作，严禁再次发起写入请求，直接总结排查结论即可。"
    )
)


def build_hitl_workflow(all_tools: list):
    llm_with_tools = llm.bind_tools(all_tools)
    tool_map = {t.name: t for t in all_tools}

    async def agent_node(state: AgentState):
        step = state.get("step_count", 0) + 1
        response = await llm_with_tools.ainvoke([SYSTEM_PROMPT] + state["messages"])
        return {"messages": [response], "step_count": step}

    async def execute_tool_calls(state: AgentState):
        last_msg = state["messages"][-1]
        tool_messages = []
        for call in last_msg.tool_calls:
            name = call["name"]
            args = call["args"]
            try:
                output = await tool_map[name].ainvoke(args)
            except Exception as e:
                output = f"工具执行异常: {str(e)}"
            tool_messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        return {"messages": tool_messages}

    def route_after_agent(state: AgentState):
        if state.get("step_count", 0) >= 8:
            return END
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)
        if not tool_calls:
            return END
        if any(c["name"] in SENSITIVE_TOOLS for c in tool_calls):
            return "sensitive_tools"
        return "safe_tools"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", execute_tool_calls)
    graph.add_node("sensitive_tools", execute_tool_calls)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"safe_tools": "safe_tools", "sensitive_tools": "sensitive_tools", END: END},
    )
    graph.add_edge("safe_tools", "agent")
    graph.add_edge("sensitive_tools", "agent")

    return graph.compile(checkpointer=MemorySaver(), interrupt_before=["sensitive_tools"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(BASE_DIR, "servers", "log_server.py")],
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    db_server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(BASE_DIR, "servers", "db_server.py")],
        env={**os.environ, "PYTHONUTF8": "1"},
    )

    async with AsyncExitStack() as stack:
        log_read, log_write = await stack.enter_async_context(stdio_client(log_server))
        log_session = await stack.enter_async_context(ClientSession(log_read, log_write))
        await log_session.initialize()

        db_read, db_write = await stack.enter_async_context(stdio_client(db_server))
        db_session = await stack.enter_async_context(ClientSession(db_read, db_write))
        await db_session.initialize()

        log_tools = [wrap_mcp_tool(log_session, t) for t in (await log_session.list_tools()).tools]
        db_tools = [wrap_mcp_tool(db_session, t) for t in (await db_session.list_tools()).tools]
        all_tools = log_tools + db_tools + [search_ops_manual]

        app.state.agent_graph = build_hitl_workflow(all_tools)
        app.state.tool_names = [t.name for t in all_tools]
        print(f"🚀 FastAPI 服务就绪，已挂载全部能力: {app.state.tool_names}")
        yield


app = FastAPI(title="DevPilot SRE Workbench", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    thread_id: str


class ApproveRequest(BaseModel):
    thread_id: str
    approved: bool


def format_sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_workflow(graph, input_payload, config: dict):
    """统一将 LangGraph 的节点增量更新转换为 SSE 事件流"""
    async for chunk in graph.astream(input_payload, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if node_name == "agent":
                ai_msg = update["messages"][-1]
                step = update.get("step_count", 1)
                tool_calls = getattr(ai_msg, "tool_calls", None)
                if tool_calls:
                    for c in tool_calls:
                        yield format_sse({
                            "type": "tool_plan",
                            "step": step,
                            "tool": c["name"],
                            "args": c["args"],
                            "is_sensitive": c["name"] in SENSITIVE_TOOLS,
                        })
                else:
                    yield format_sse({"type": "agent_think", "step": step, "text": "证据齐备，正在汇总诊断报告..."})

            elif node_name in ("safe_tools", "sensitive_tools"):
                for t_msg in update["messages"]:
                    yield format_sse({
                        "type": "tool_result",
                        "node": node_name,
                        "output": t_msg.content,
                    })

    snapshot = await graph.aget_state(config)
    if snapshot.next and "sensitive_tools" in snapshot.next:
        pending_msg = snapshot.values["messages"][-1]
        yield format_sse({
            "type": "interrupt",
            "thread_id": config["configurable"]["thread_id"],
            "calls": [{"name": c["name"], "args": c["args"]} for c in pending_msg.tool_calls],
        })
    else:
        final_text = snapshot.values["messages"][-1].content
        yield format_sse({"type": "final", "content": final_text})

    yield format_sse({"type": "done"})


@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "tools": app.state.tool_names}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    input_payload = {"messages": [HumanMessage(content=req.message)], "step_count": 0}
    return StreamingResponse(
        stream_workflow(app.state.agent_graph, input_payload, config),
        media_type="text/event-stream",
    )


@app.post("/api/chat/approve")
async def chat_approve(req: ApproveRequest):
    graph = app.state.agent_graph
    config = {"configurable": {"thread_id": req.thread_id}}
    snapshot = await graph.aget_state(config)

    if not (snapshot.next and "sensitive_tools" in snapshot.next):
        async def empty_err():
            yield format_sse({"type": "final", "content": "当前会话没有待审批的挂起任务。"})
            yield format_sse({"type": "done"})
        return StreamingResponse(empty_err(), media_type="text/event-stream")

    if not req.approved:
        pending_msg = snapshot.values["messages"][-1]
        reject_msgs = [
            ToolMessage(
                content="【人工审批拒绝】运维管理员在网页端拒绝执行该数据修改操作，请停止写入并直接输出诊断总结。",
                tool_call_id=c["id"],
            )
            for c in pending_msg.tool_calls
        ]
        await graph.aupdate_state(config, {"messages": reject_msgs}, as_node="sensitive_tools")

    return StreamingResponse(
        stream_workflow(graph, None, config),
        media_type="text/event-stream",
    )