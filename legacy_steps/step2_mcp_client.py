import asyncio
import json
import os
import sys
from dotenv import load_dotenv
from openai import OpenAI
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# 加载第一阶段配置好的阿里云百炼 .env 参数
load_dotenv()
llm = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)
CHAT_MODEL = os.getenv("CHAT_MODEL")

# 指定要拉起的 MCP Server 脚本路径
SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "step2_log_server.py")
server_params = StdioServerParameters(
    command=sys.executable,
    args=[SERVER_SCRIPT],
)


async def run_chat_loop():
    # 1. 建立与 MCP Server 的跨进程通信管道
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 2. 自动发现 Server 提供的所有工具，转换成大模型可识别的格式
            tools_resp = await session.list_tools()
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    },
                }
                for tool in tools_resp.tools
            ]
            print(f"🔌 MCP 连接成功！已自动挂载工具: {[t.name for t in tools_resp.tools]}\n")

            while True:
                user_q = input("请输入排障指令（输入 quit 退出）：").strip()
                if user_q.lower() == "quit":
                    break
                if not user_q:
                    continue

                messages = [
                    {
                        "role": "system",
                        "content": "你是一名资深运维排障助手，善于调用提供的日志工具排查问题并给出清晰结论。",
                    },
                    {"role": "user", "content": user_q},
                ]

                # 3. Agent 推理与工具调用循环（最多允许连续调用 5 轮）
                for _ in range(5):
                    response = llm.chat.completions.create(
                        model=CHAT_MODEL,
                        messages=messages,
                        tools=openai_tools,
                    )
                    ai_msg = response.choices[0].message

                    # 如果模型没有请求调用工具，直接输出最终答案
                    if not ai_msg.tool_calls:
                        print("\n✅ AI 诊断报告：\n" + ai_msg.content + "\n" + "=" * 60 + "\n")
                        break

                    messages.append(ai_msg)

                    # 4. 遍历模型点名要用的工具，转发给 MCP Server 执行
                    for call in ai_msg.tool_calls:
                        tool_name = call.function.name
                        tool_args = json.loads(call.function.arguments or "{}")
                        print(f"  🤖 [模型决策] 调用 MCP 工具 -> {tool_name}({tool_args})")

                        mcp_result = await session.call_tool(tool_name, arguments=tool_args)
                        result_text = mcp_result.content[0].text
                        print(f"  📄 [MCP 返回]\n{result_text}\n")

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call.id,
                                "content": result_text,
                            }
                        )


if __name__ == "__main__":
    asyncio.run(run_chat_loop())