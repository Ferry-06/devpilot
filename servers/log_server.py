import os
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("DevPilotLogServer")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_FILE_PATH = os.path.join(BASE_DIR, "data", "system.log")


@mcp.tool()
def search_error_logs(keyword: str = "ERROR", max_lines: int = 20) -> str:
    """根据关键词检索本地系统日志（system.log）中的匹配记录。

    Args:
        keyword: 要搜索的关键词，例如 ERROR、MySQL、Redis、1045
        max_lines: 最多返回的匹配日志行数，默认 20 行
    """
    if not os.path.exists(LOG_FILE_PATH):
        return "错误：系统日志文件 data/system.log 不存在。"

    matched = []
    with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if keyword.lower() in line.lower():
                matched.append(line.strip())

    if not matched:
        return f"未在日志中找到包含关键词 '{keyword}' 的记录。"

    return "\n".join(matched[-max_lines:])


@mcp.tool()
def get_recent_logs(lines: int = 5) -> str:
    """获取本地系统日志（system.log）末尾最新生成的若干行记录，用于快速巡检系统状态。

    Args:
        lines: 需要查看的最新日志行数，默认 5 行
    """
    if not os.path.exists(LOG_FILE_PATH):
        return "错误：系统日志文件 data/system.log 不存在。"

    with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
        all_lines = [line.strip() for line in f if line.strip()]

    return "\n".join(all_lines[-lines:])


if __name__ == "__main__":
    mcp.run(transport="stdio")