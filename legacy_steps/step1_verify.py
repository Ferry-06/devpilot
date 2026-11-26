import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
)

# 1. 测试通义千问对话模型 (qwen-plus)
chat_resp = client.chat.completions.create(
    model=os.getenv("CHAT_MODEL"),
    messages=[{"role": "user", "content": "你好，请用一句话回复：阿里云百炼环境配置成功！"}],
)
print("对话接口测试：", chat_resp.choices[0].message.content)

# 2. 测试通用文本向量模型 (text-embedding-v3)
emb_resp = client.embeddings.create(
    model=os.getenv("EMBEDDING_MODEL"),
    input="测试文本向量化",
)
vector = emb_resp.data[0].embedding
print(f"向量接口测试：成功获取向量，维度长度为 {len(vector)}，前3位为 {vector[:3]}")