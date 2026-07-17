# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入相关模块和依赖
# ============================================================

# 导入操作系统模块
import os

import pickle
# 导入PDF解析与文本切分方法
from src.parser.pdf_parse import load_pdf, texts_split
# 导入BM25检索器
from src.retriever.bm25_retriever import BM25
# 导入TFIDF检索器
from src.retriever.tfidf_retriever import TFIDF
# 导入Faiss向量检索器
from src.retriever.faiss_retriever import FaissRetriever
# 导入Milvus向量检索器   （这里对系统内存开始有限制了，只要内存够了顺利就可以生成milvusdb文件）
from src.retriever.milvus_retriever import MilvusRetriever 
# 导入路径常量
from src.constant import raw_docs_path, clean_docs_path, split_docs_path
# 导入LLM清洗客户端
from src.client.llm_clean_client import request_llm_clean




# raw_docs_path = base_dir + "data/processed_docs/raw_docs.pkl"
# clean_docs_path = base_dir + "data/processed_docs/clean_docs.pkl"
# split_docs_path = base_dir + "data/processed_docs/split_docs.pkl"
# ============================================================
#   Step 1: 解析PDF并保存原始文档
# ============================================================
print("Step 1: 解析PDF并保存原始文档")
# 如果原始文档文件不存在，则解析PDF
if not os.path.exists(raw_docs_path):
    # 调用PDF解析函数，获取文档对象列表
    raw_docs = load_pdf()
    # 打印解析出来的page数
    print("文档page数:", len(raw_docs))
    # 将原始文档序列化并保存到文件
    pickle.dump(raw_docs, open(raw_docs_path, "wb"))
else:
    # 如果文件已存在，则直接加载序列化数据
    raw_docs = pickle.load(open(raw_docs_path, "rb"))
    # 打印加载的文档page数
    print("加载文档page数:", len(raw_docs))

# ============================================================
#   Step 2: 文本清洗和整理
# ============================================================
print("Step 2: 文本清洗和整理")
# 如果清洗后的文档文件不存在，则进行文本清洗
if not os.path.exists(clean_docs_path):
    # 调用LLM接口清洗原始文档
    clean_docs = request_llm_clean(raw_docs)
    # 打印清洗后文档page数
    print("清洗后文档page数:", len(clean_docs))
    # 将清洗后的文档序列化保存
    pickle.dump(clean_docs, open(clean_docs_path, "wb"))
else:
    # 如果已存在，则直接加载清洗后的文档
    clean_docs = pickle.load(open(clean_docs_path, "rb"))
    # 打印加载的清洗文档page数
    print("加载清洗文档page数:", len(clean_docs))

# ============================================================
#   Step 3: 文档切分+  入库mongodb
# ============================================================
print("Step 3: 文档切分")
# 如果分割后的文档文件不存在，则进行文档切分
if not os.path.exists(split_docs_path):
    # 调用文本切分函数，得到分块文档
    split_docs = texts_split(clean_docs)
    # 打印解析后文档总数
    print("解析后文档总数:", len(split_docs))
    # 将分割后的文档序列化保存
    pickle.dump(split_docs, open(split_docs_path, "wb"))

else:
    # 如果分割文档已存在，则直接加载
    split_docs = pickle.load(open(split_docs_path, "rb"))
    # 打印加载的分割文档总数
    print("加载解析文档总数:", len(split_docs))

# ============================================================
#   Step 4: 索引入库及样例召回测试
# ============================================================
print("Step 4: 索引入库及样例召回测试")
# 构建BM25检索器，传入切分文档
bm25_retriever = BM25(split_docs) 
# 使用BM25根据查询召回topk文档
candidate_docs = bm25_retriever.retrieve_topk("介绍一下离车后自动上锁功能", topk=3)
# 打印BM25召回样例
print("BM25召回样例:")
print(candidate_docs)
# 打印分隔线
print("="*100)

# 构建Milvus检索器，传入切分文档
milvus_retriever = MilvusRetriever(split_docs) 
# 使用Milvus (BGE-M3) 根据查询召回topk文档
candidate_docs = milvus_retriever.retrieve_topk("介绍一下离车后自动上锁功能", topk=3)
# 打印BGE-M3召回样例
print("BGE-M3召回样例:")
print(candidate_docs)
