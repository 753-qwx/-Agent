import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import spacy
from typing import List, Dict, Tuple
import openai  # 需要 pip install openai

# ---------- 初始化 ----------
openai.api_key = "YOUR_API_KEY"
embedder = SentenceTransformer('all-MiniLM-L6-v2')  # 生成向量
nlp = spacy.load("en_core_web_sm")  # 实体抽取，也可用 zh_core_web_sm 处理中文

# ---------- 模拟知识库 ----------
# 实际应从文件读取，这里手工创建几个示例笔记块
documents = [
    {"id": "note_1", "text": "API幂等性常用方案：客户端传递唯一请求ID，服务端存储已处理的ID到数据库去重表。"},
    {"id": "note_2", "text": "Kafka保证分区内消息有序，且生产者开启幂等后，会为每个分区分配序列号，避免重复。"},
    {"id": "note_3", "text": "Redis SETNX可以实现分布式锁，但需要处理锁过期和续期问题。"},
    {"id": "note_4", "text": "Kafka的事务ID可以跨分区实现端到端幂等，适用于消息队列中的高可靠性场景。"},
    {"id": "note_5", "text": "去重表在高并发下可能成为性能瓶颈，可考虑基于滑动窗口的布隆过滤器。"},
]

# 构建向量索引
doc_texts = [doc["text"] for doc in documents]
doc_vectors = embedder.encode(doc_texts)
dim = doc_vectors.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(doc_vectors)

# 构建轻量级知识图谱：实体 -> 文档id列表
entity_to_docs = {}
for doc in documents:
    doc_id = doc["id"]
    text = doc["text"]
    # 抽取简单名词短语作为实体（实际可用NER获得更准确实体）
    ents = [ent.text for ent in nlp(text).ents]  # 需要英文模型，中文可换
    if not ents:
        # 降级：取每个词性为PROPN或NOUN的词
        ents = [token.text for token in nlp(text) if token.pos_ in ("PROPN", "NOUN")]
    for ent in ents:
        entity_to_docs.setdefault(ent, set()).add(doc_id)

# ---------- 1. 文档解析与嵌入 Agent (已在上方完成) ----------

# ---------- 2. 关联发现 Agent（长链推理）----------
def multi_hop_retrieval(query: str, hops: int = 2) -> Tuple[List[str], List[Dict]]:
    # 第一跳：向量检索直接相关文档
    query_vec = embedder.encode([query])[0]
    distances, indices = index.search(np.array([query_vec]), k=3)
    first_hop_docs = [documents[i] for i in indices[0]]
    first_hop_ids = [d["id"] for d in first_hop_docs]
    
    # 提取实体
    all_entities = set()
    for doc in first_hop_docs:
        ents = [ent.text for ent in nlp(doc["text"]).ents] or [
            token.text for token in nlp(doc["text"]) if token.pos_ in ("PROPN", "NOUN")
        ]
        all_entities.update(ents)
    
    # 多跳推理：根据实体找到关联文档（跳过已在第一跳的）
    second_hop_ids = set()
    for ent in all_entities:
        for doc_id in entity_to_docs.get(ent, []):
            if doc_id not in first_hop_ids:
                second_hop_ids.add(doc_id)
    
    # 合并结果
    all_relevant_docs = first_hop_docs + [documents[int(doc_id.split('_')[-1])-1] for doc_id in second_hop_ids]
    # 去重（按id）
    seen = set()
    unique_docs = []
    for d in all_relevant_docs:
        if d["id"] not in seen:
            seen.add(d["id"])
            unique_docs.append(d)
    
    # 构建推理路径文本
    reasoning_path = f"用户问题: {query}\n"
    reasoning_path += f"第一跳检索到笔记: {[d['id'] for d in first_hop_docs]}\n"
    reasoning_path += f"从中提取实体: {list(all_entities)[:5]}\n"
    reasoning_path += f"通过实体关联到第二跳笔记: {list(second_hop_ids)}\n"
    reasoning_path += "推理路径示意: " + " -> ".join([d["id"] for d in unique_docs[:5]])
    
    return reasoning_path, unique_docs

# ---------- 3. 灵感合成 Agent ----------
def generate_inspiration(query: str, reasoning_path: str, docs: List[Dict]) -> str:
    # 组合上下文
    context = "\n".join([f"[{d['id']}] {d['text']}" for d in docs])
    prompt = f"""
你是一个创意分析师。根据以下用户的问题和检索到的笔记片段，请按两个方向输出灵感：

1. 类比灵感：将笔记中的某个机制应用到另一个场景。
2. 矛盾灵感：指出笔记之间的冲突点，并据此提出新的问题或改进。

用户问题: {query}

推理路径:
{reasoning_path}

笔记内容:
{context}

请输出：
类比灵感:
矛盾灵感:
"""
    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return response.choices[0].message.content

# ---------- 主流程（多 Agent 协作） ----------
def main():
    user_query = "如何设计高可用的消息去重方案？"
    print(f"用户问题: {user_query}\n")
    
    # 关联发现 Agent（长链推理）
    reasoning_path, relevant_docs = multi_hop_retrieval(user_query, hops=2)
    print("=== 关联发现 Agent 输出 ===")
    print(reasoning_path)
    print("\n相关笔记:")
    for d in relevant_docs:
        print(f"  {d['id']}: {d['text']}")
    
    # 灵感合成 Agent
    inspiration = generate_inspiration(user_query, reasoning_path, relevant_docs)
    print("\n=== 灵感合成 Agent 输出 ===")
    print(inspiration)

if __name__ == "__main__":
    main()