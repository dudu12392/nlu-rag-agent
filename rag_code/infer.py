# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入相关模块和依赖
# ============================================================

# 导入操作系统相关模块
import os
# 导入pickle用于对象的序列化
import pickle
# 导入time用于计时
import time
# 导入BM25检索模块
from src.retriever.bm25_retriever import BM25
# 导入TFIDF检索模块
from src.retriever.tfidf_retriever import TFIDF
# 导入faiss向量检索模块
from src.retriever.faiss_retriever import FaissRetriever
# 导入Milvus向量检索模块 
from src.retriever.milvus_retriever import MilvusRetriever 
# 导入本地LLM模型问答接口
from src.client.llm_local_client import request_chat
# 导入HyDE生成扩展接口
from src.client.llm_hyde_client import request_hyde
# 导入稠密特征精排模块
from src.reranker.bge_m3_reranker import BGEM3ReRanker 
# 导入精排模型路径常量
from src.constant import bge_reranker_tuned_model_path
# 导入结果去重与后处理工具
from src.utils import merge_docs, post_processing

# ============================================================
#   检索器等warmstart初始化
# ============================================================

# 初始化BM25检索器，docs=None表示用默认数据，retrieve=True代表直接检索模式
bm25_retriever = BM25(docs=None, retrieve=True)
# 初始化Milvus稠密检索器
milvus_retriever = MilvusRetriever(docs=None, retrieve=True) 
# 初始化BGE-M3 reranker（精排）对象
bge_m3_reranker = BGEM3ReRanker(model_path=bge_reranker_tuned_model_path)
# 用一条测试数据唤醒milvus索引结构
milvus_retriever.retrieve_topk("这是一条测试数据", topk=3)

# ============================================================
#   启动交互式检索和问答环节
# ============================================================

# 启动一个无限循环，持续进行用户问答
while True:
    # 用户输入查询问题
    query = input("输入—>")

    # ============================================================
    #   检索环节
    # ============================================================
    # 记录BM25召回前的时间
    t1 = time.time()
    # 使用BM25进行检索，召回前top10的文档
    bm25_docs = bm25_retriever.retrieve_topk(query, topk=10)
    # 打印BM25检索样例
    print("BM25召回样例:")
    print(bm25_docs)
    print("="*100)
    # 记录BM25召回后的时间
    t2 = time.time()

    # ============================================================
    #   BGE-M3稠密+稀疏召回及RRF融合
    # ============================================================
    # 使用Milvus+BGE-M3进行召回
    milvus_docs = milvus_retriever.retrieve_topk(query, topk=10)
    # 打印BGE-M3稠密召回样例
    print("BGE-M3召回样例:")
    print(milvus_docs)
    print("="*100)
    # 记录当前时间
    t3 = time.time()

    # ============================================================
    #   文档去重融合
    # ============================================================
    # 融合BM25和Milvus召回文档，去重
    merged_docs = merge_docs(bm25_docs, milvus_docs)
    # 打印融合后文档
    print(merged_docs)
    print("="*100)

    # ============================================================
    #   文档精排部分
    # ============================================================
    # 对去重后的文档精排，取前5
    ranked_docs = bge_m3_reranker.rank(query, merged_docs, topk=5)
    # 打印精排后的文档
    print(ranked_docs)
    print("="*100)

    # ============================================================
    #   构造上下文并调用大模型生成答案
    # ============================================================
    # 构造prompt上下文，格式：【编号】内容
    context = "\n".join(["【" + str(idx+1) + "】" + doc.page_content for idx, doc in enumerate(ranked_docs)])
    # 发起对话流式请求
    res_handler = request_chat(query, context, stream=True)
    # 初始化接收response字符串
    response = ""
    # 实时接收和拼接答案流
    for r in res_handler:
        # 取出增量内容
        uttr = r.choices[0].delta.content
        # 拼入最终response
        response += uttr 
        # 实时打印增量内容
        print(uttr, end='')
    # 打印分隔线
    print("\n" + "="*100)

    # ============================================================
    #   答案结果后处理部分
    # ============================================================
    # 对输出结果进行格式后处理
    answer = post_processing(response, ranked_docs)
    # 打印最终答案
    print("\n答案—>", answer)

