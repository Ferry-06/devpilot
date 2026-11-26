import asyncio
import math
import os
import re
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI
from pydantic import Field, create_model
from rank_bm25 import BM25Okapi

load_dotenv()
API_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")
CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

emb_client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
llm = ChatOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    model=CHAT_MODEL,
    temperature=0,
)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fa5]", text.lower())


def get_embedding(text: str) -> list[float]:
    resp = emb_client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot / norm if norm else 0.0


print("正在加载 manual.txt 并构建混合检索索引...")
manual_path = os.path.join(os.path.dirname(__file__), "manual.txt")
with open(manual_path, "r", encoding="utf-8") as f:
    CHUNKS = [p.strip() for p in f.read().split("\n\n") if p.strip()]

CHUNK_VECTORS = [get_embedding(c) for c in CHUNKS]
BM25_INDEX = BM25Okapi([tokenize(c) for c in CHUNKS])


def hybrid_search(query: str, top_k: int = 2) -> list[str]:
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

    best_indices = [idx for idx, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]]
    return [CHUNKS[i] for i in best_indices]


@tool
def search_ops_manual(query: str) -> str:
    """检索本地运维规范手册（manual.txt）。当查到具体报错码（如 Error 1045、502、Redis OOM）或系统异常后，必须调用此工具查找官方解决方案。"""
    docs = hybrid_search(query, top_k=2)
    return "\n".join(f"- {d}" for d in docs)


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
        "你是一名资深 SRE 智能排障工作台（DevPilot）。处理用户的系统故障排查请求时，请严格遵循以下两步闭环：\n"
        "1. 【先取证】：优先调用日志工具（search_error_logs 或 get_recent_logs）读取真实报错日志，提取精确错误码或异常现象；\n"
        "2. 【再查规范】：拿到具体报错信息后，必须调用 search_ops_manual 工具检索公司运维手册，获取官方处理方案；\n"
        "3. 【综合诊断】：结合日志现场与手册规范，分条给出清晰的根因分析与排查步骤。"
    )
)


def build_workflow(all_tools: list):
    llm_with_tools = llm.bind_tools(all_tools)
    tool_map = {t.name: t for t in all_tools}

    async def agent_node(state: AgentState):
        step = state.get("step_count", 0) + 1
        print(f"\n🧠 [节点: agent_node | 第 {step} 轮推理] 正在分析当前证据并规划下一步...")
        response = await llm_with_tools.ainvoke([SYSTEM_PROMPT] + state["messages"])
        return {"messages": [response], "step_count": step}

    async def tools_node(state: AgentState):
        last_msg = state["messages"][-1]
        tool_messages = []
        for call in last_msg.tool_calls:
            name = call["name"]
            args = call["args"]
            source_tag = "RAG知识库" if name == "search_ops_manual" else "MCP日志服务"
            print(f"  🔧 [节点: tools_node | {source_tag}] 执行工具 -> {name}({args})")

            try:
                target_tool = tool_map[name]
                output = await target_tool.ainvoke(args)
            except Exception as e:
                output = f"工具执行异常: {str(e)}，请检查参数后重试。"

            print(f"  📄 [返回结果]\n{output}\n")
            tool_messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        return {"messages": tool_messages}

    def should_continue(state: AgentState):
        if state.get("step_count", 0) >= 6:
            print("⚠️ [熔断保护] 达到最大推理步数上限，强制结束流程。")
            return END
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


async def main():
    server_script = os.path.join(os.path.dirname(__file__), "step2_log_server.py")
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
        env={**os.environ, "PYTHONUTF8": "1"},
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools_resp = await session.list_tools()

            mcp_wrapped = [wrap_mcp_tool(session, t) for t in mcp_tools_resp.tools]
            all_tools = mcp_wrapped + [search_ops_manual]
            print(f"✅ DevPilot 工作台就绪！已加载全部能力: {[t.name for t in all_tools]}\n")

            app = build_workflow(all_tools)

            while True:
                user_q = input("请输入排障需求（输入 quit 退出）：").strip()
                if user_q.lower() == "quit":
                    break
                if not user_q:
                    continue

                final_state = await app.ainvoke(
                    {"messages": [HumanMessage(content=user_q)], "step_count": 0}
                )
                print("=" * 60)
                print("🎯 最终联合诊断报告：\n")
                print(final_state["messages"][-1].content)
                print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())