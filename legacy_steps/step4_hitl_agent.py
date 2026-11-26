import asyncio
from contextlib import AsyncExitStack
import math
import os
import re
import sys
from typing import Annotated, TypedDict
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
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
llm = ChatOpenAI(api_key=API_KEY, base_url=BASE_URL, model=CHAT_MODEL, temperature=0)

# 定义需要人工审批的高危工具白名单
SENSITIVE_TOOLS = {"execute_db_remediation"}


# ================= 模块一：混合检索 RAG（manual.txt） =================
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


# ================= 模块二：MCP 工具动态适配器 =================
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


# ================= 模块三：带人工审批断点的 LangGraph 状态机 =================
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int


SYSTEM_PROMPT = SystemMessage(
    content=(
        "你是一名资深 SRE 智能排障与修复工作台（DevPilot）。请遵循以下工程规范：\n"
        "1. 先调用日志工具（search_error_logs / get_recent_logs）定位系统报错，再调用 search_ops_manual 查阅官方规范；\n"
        "2. 如需核实配置中心状态或受损订单，调用 query_business_db 执行 SELECT 只读查询；\n"
        "3. 只有当用户明确要求修复数据且证据充分时，才调用 execute_db_remediation 发起 UPDATE 修复请求（该操作会自动触发人工审批）；\n"
        "4. 若人工审批拒绝了修复操作，严禁再次发起写入请求，直接总结排查结论即可。"
    )
)


def build_hitl_workflow(all_tools: list):
    llm_with_tools = llm.bind_tools(all_tools)
    tool_map = {t.name: t for t in all_tools}

    async def agent_node(state: AgentState):
        step = state.get("step_count", 0) + 1
        print(f"\n🧠 [节点: agent | 第 {step} 轮推理] 正在分析状态并规划下一步...")
        response = await llm_with_tools.ainvoke([SYSTEM_PROMPT] + state["messages"])
        return {"messages": [response], "step_count": step}

    async def execute_tool_calls(state: AgentState, node_label: str):
        last_msg = state["messages"][-1]
        tool_messages = []
        for call in last_msg.tool_calls:
            name = call["name"]
            args = call["args"]
            print(f"  🔧 [节点: {node_label}] 执行工具 → {name}({args})")
            try:
                output = await tool_map[name].ainvoke(args)
            except Exception as e:
                output = f"工具执行异常: {str(e)}"
            print(f"  📄 [返回结果]\n{output}\n")
            tool_messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
        return {"messages": tool_messages}

    async def safe_tools_node(state: AgentState):
        return await execute_tool_calls(state, "safe_tools · 只读取证")

    async def sensitive_tools_node(state: AgentState):
        return await execute_tool_calls(state, "sensitive_tools · 已获批写入")

    def route_after_agent(state: AgentState):
        if state.get("step_count", 0) >= 8:
            print("⚠️ [熔断保护] 达到最大步数限制，强制结束。")
            return END
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)
        if not tool_calls:
            return END
        # 只要本轮调用中包含高危写入工具，就路由到受控的 sensitive_tools 节点（触发断点）
        if any(c["name"] in SENSITIVE_TOOLS for c in tool_calls):
            return "sensitive_tools"
        return "safe_tools"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("safe_tools", safe_tools_node)
    graph.add_node("sensitive_tools", sensitive_tools_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"safe_tools": "safe_tools", "sensitive_tools": "sensitive_tools", END: END},
    )
    graph.add_edge("safe_tools", "agent")
    graph.add_edge("sensitive_tools", "agent")

    # 启用内存检查点，并在进入 sensitive_tools 节点前强制暂停等待人工审批
    memory = MemorySaver()
    return graph.compile(checkpointer=memory, interrupt_before=["sensitive_tools"])


# ================= 模块四：同时挂载双 MCP Server 并运行交互闭环 =================
async def main():
    base_dir = os.path.dirname(__file__)
    log_server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(base_dir, "step2_log_server.py")],
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    db_server = StdioServerParameters(
        command=sys.executable,
        args=[os.path.join(base_dir, "step4_db_server.py")],
        env={**os.environ, "PYTHONUTF8": "1"},
    )

    # 使用 AsyncExitStack 优雅管理多个跨进程 MCP 会话的生命周期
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

        print(f"✅ 双 MCP Server + RAG 挂载成功！全部工具: {[t.name for t in all_tools]}\n")
        app = build_hitl_workflow(all_tools)

        while True:
            user_q = input("请输入排障与修复指令（输入 quit 退出）：").strip()
            if user_q.lower() == "quit":
                break
            if not user_q:
                continue

            # 每次新任务分配独立的 thread_id 保存状态快照
            config = {"configurable": {"thread_id": f"task_{uuid.uuid4().hex[:8]}"}}
            await app.ainvoke({"messages": [HumanMessage(content=user_q)], "step_count": 0}, config=config)

            # 检查状态机是否停在 sensitive_tools 审批断点上
            snapshot = await app.aget_state(config)
            while snapshot.next and "sensitive_tools" in snapshot.next:
                pending_msg = snapshot.values["messages"][-1]
                print("\n" + "!" * 60)
                print("🛑 [Human-in-the-loop 人工审批拦截] 模型请求执行高危写入操作：")
                for call in pending_msg.tool_calls:
                    print(f"   目标工具: {call['name']}")
                    print(f"   执行参数: {call['args']}")
                print("!" * 60)

                decision = input("👉 是否批准执行上述变更？输入 y 批准 / 输入 n 拒绝：").strip().lower()
                if decision == "y":
                    print("✅ 人工已批准，恢复状态机执行写入...\n")
                    # 传入 None 表示从断点处继续向下执行 sensitive_tools
                    await app.ainvoke(None, config=config)
                else:
                    print("🚫 人工已拒绝，向状态机注入拒绝回执...\n")
                    reject_msgs = [
                        ToolMessage(
                            content="【人工审批拒绝】运维管理员拒绝执行该数据修改操作，请停止写入并直接汇总当前诊断结果。",
                            tool_call_id=c["id"],
                        )
                        for c in pending_msg.tool_calls
                    ]
                    # 模拟 sensitive_tools 节点返回拒绝结果，推进图流转回 agent 节点收尾
                    await app.aupdate_state(config, {"messages": reject_msgs}, as_node="sensitive_tools")
                    await app.ainvoke(None, config=config)

                snapshot = await app.aget_state(config)

            print("=" * 60)
            print("🎯 最终工作台报告：\n")
            print(snapshot.values["messages"][-1].content)
            print("=" * 60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())