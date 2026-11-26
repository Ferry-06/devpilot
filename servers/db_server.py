import os
import sqlite3
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("DevPilotDBServer")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "business.db")


def init_mock_db():
    """初始化本地模拟业务数据库（仅在首次启动或表不存在时写入初始数据）"""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS service_configs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            service_name TEXT NOT NULL,
            config_key TEXT NOT NULL,
            config_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            error_detail TEXT
        )
    """)

    cur.execute("SELECT COUNT(*) FROM service_configs")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO service_configs (service_name, config_key, config_value, updated_at) VALUES (?, ?, ?, ?)",
            [
                ("mysql_prod", "password_sync_status", "OUT_OF_SYNC", "2026-11-25 09:30:00"),
                ("mysql_prod", "port", "3306", "2026-11-25 09:00:00"),
                ("redis_cache", "maxmemory_policy", "noeviction", "2026-11-25 09:00:00"),
            ],
        )

    cur.execute("SELECT COUNT(*) FROM orders")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO orders (order_id, user_id, amount, status, error_detail) VALUES (?, ?, ?, ?, ?)",
            [
                ("ORD-20261125-001", "U1008", 299.0, "PAID", ""),
                ("ORD-20261125-002", "U1024", 599.0, "FAILED", "DB Error 1045 连接拒绝"),
                ("ORD-20261125-003", "U1056", 128.0, "FAILED", "DB Error 1045 连接拒绝"),
            ],
        )
    conn.commit()
    conn.close()


init_mock_db()


@mcp.tool()
def query_business_db(sql: str) -> str:
    """只读查询本地业务数据库（business.db），仅允许执行 SELECT 语句。
    可用表结构：
    1. service_configs(id, service_name, config_key, config_value, updated_at)
    2. orders(order_id, user_id, amount, status, error_detail)

    Args:
        sql: 合法的 SQLite SELECT 查询语句
    """
    clean_sql = sql.strip()
    if not clean_sql.upper().startswith("SELECT"):
        return "安全拦截：query_business_db 仅允许执行 SELECT 只读查询。"
    if ";" in clean_sql.rstrip(";"):
        return "安全拦截：禁止一次执行多条 SQL 语句。"

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(clean_sql)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = cur.fetchall()
        conn.close()

        if not rows:
            return "查询成功，但未匹配到任何记录。"
        header = " | ".join(columns)
        body = "\n".join(" | ".join(str(cell) for cell in row) for row in rows)
        return f"{header}\n{'-' * len(header)}\n{body}"
    except Exception as e:
        return f"SQL 查询报错: {str(e)}"


@mcp.tool()
def execute_db_remediation(sql: str, reason: str) -> str:
    """【高危写操作】执行业务数据库配置修复或订单状态补偿（仅允许带 WHERE 条件的 UPDATE 语句）。

    Args:
        sql: 必须包含 WHERE 条件的 UPDATE 语句
        reason: 执行此次数据修改的运维依据说明
    """
    clean_sql = sql.strip()
    upper_sql = clean_sql.upper()
    if not upper_sql.startswith("UPDATE") or "WHERE" not in upper_sql:
        return "安全拦截：仅允许执行带 WHERE 条件的 UPDATE 修复语句，禁止全表更新或删除操作。"
    if ";" in clean_sql.rstrip(";"):
        return "安全拦截：禁止一次执行多条 SQL 语句。"

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(clean_sql)
        affected = cur.rowcount
        conn.commit()
        conn.close()
        return f"修复执行成功（受影响行数: {affected}），变更原因: {reason}"
    except Exception as e:
        return f"SQL 修复执行失败: {str(e)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")