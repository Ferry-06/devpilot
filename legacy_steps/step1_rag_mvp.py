import math
import os
import re
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi

# 1. 加载环境变量并初始化阿里云百炼客户端
load_dotenv()
client = OpenAI(api_key=os.getenv("API_KEY"), base_url=os.getenv("BASE_URL"))


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文/数字按完整单词切分，中文按单字切分"""
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fa5]", text.lower())


def get_embedding(text: str) -> list[float]:
    """调用阿里云百炼 text-embedding-v3，将文本转为 1024 维向量"""
    resp = client.embeddings.create(model=os.getenv("EMBEDDING_MODEL"), input=text)
    return resp.data[0].embedding


def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    """计算两个向量的余弦相似度（越接近 1 代表语义越相似）"""
    dot = sum(a * b for a, b in zip(v1, v2))
    norm = math.sqrt(sum(a * a for a in v1)) * math.sqrt(sum(b * b for b in v2))
    return dot / norm if norm else 0.0


# ================= 阶段 A：启动时构建混合索引 =================
print("正在读取 manual.txt 并构建向量 + BM25 混合索引...")
with open("manual.txt", "r", encoding="utf-8") as f:
    # 按空行切分文档，得到 4 条独立知识切片
    chunks = [p.strip() for p in f.read().split("\n\n") if p.strip()]

# 提前为每条切片算好 1024 维向量，并建立 BM25 词频索引
chunk_vectors = [get_embedding(c) for c in chunks]
bm25 = BM25Okapi([tokenize(c) for c in chunks])
print(f"索引构建完成！共加载 {len(chunks)} 条规范切片。\n")


def hybrid_search(query: str, top_k: int = 2) -> list[str]:
    """混合检索核心函数：向量语义检索 + BM25 关键词检索 + RRF 融合"""
    # 路数 1：向量检索（按语义相似度从高到低排序）
    q_vec = get_embedding(query)
    vec_scores = [(i, cosine_similarity(q_vec, v)) for i, v in enumerate(chunk_vectors)]
    vec_ranked = sorted(vec_scores, key=lambda x: x[1], reverse=True)

    # 路数 2：BM25 检索（按关键词稀有度与词频从高到低排序）
    bm25_scores = bm25.get_scores(tokenize(query))
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda x: x[1], reverse=True)

    # 融合：RRF 倒数排序融合（只看排名，不看原始分数值）
    rrf_scores = {}
    for rank, (doc_idx, _) in enumerate(vec_ranked, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (60 + rank)
    for rank, (doc_idx, _) in enumerate(bm25_ranked, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (60 + rank)

    # 打印中间排名过程，方便观察两路检索如何互补
    print(f"  -> [调试观察] 向量检索排名(切片编号): {[idx for idx, _ in vec_ranked]}")
    print(f"  -> [调试观察] BM25检索排名(切片编号): {[idx for idx, _ in bm25_ranked]}")

    # 按融合总分降序排列，取前 top_k 条原文
    final_ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [chunks[idx] for idx, _ in final_ranked[:top_k]]


# ================= 阶段 B：交互式检索增强问答 =================
while True:
    user_q = input("请输入技术问题（输入 quit 退出）：").strip()
    if user_q.lower() == "quit":
        break
    if not user_q:
        continue

    # 1. 检索最相关的 2 条规范作为“参考小抄”
    matched_docs = hybrid_search(user_q, top_k=2)
    context_text = "\n".join(f"- {doc}" for doc in matched_docs)
    print(f"\n[最终命中并送给大模型的参考资料]：\n{context_text}\n")

    # 2. 拼装防幻觉提示词，让通义千问严格依据小抄作答
    prompt = f"""你是一名严谨的技术运维助手。请严格根据以下【参考资料】回答用户问题。
如果【参考资料】中没有包含问题的答案，请直接回复“知识库中未找到相关规范”，严禁依靠你自己的外部知识编造。

【参考资料】
{context_text}

【用户问题】
{user_q}"""

    resp = client.chat.completions.create(
        model=os.getenv("CHAT_MODEL"),
        messages=[{"role": "user", "content": prompt}],
    )
    print("AI 回答：\n" + resp.choices[0].message.content + "\n" + "=" * 60 + "\n")