# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#  导入所需的python标准库和自定义模块
# ============================================================  
import os
import pickle
import time
import json
import re
import random
from tqdm import tqdm
from src.retriever.bm25_retriever import BM25
from src.retriever.milvus_retriever import MilvusRetriever 
from src.client.llm_chat_client import request_chat
# from src.reranker.bge_m3_reranker import BGEM3ReRanker 
from src.reranker.qwen3_reranker_vllm import Qwen3ReRankervLLM 
from src.constant import bge_reranker_model_path
from src.constant import qwen3_4b_reranker_model_path
from src.utils import merge_docs, post_processing

# 设置随机种子，保证结果可复现
random.seed(42)


# ============================================================
#  定义用于生成模型prompt的模板
# ============================================================  
LLM_CHAT_PROMPT = """
### 信息
{context}

### 任务
你是特斯拉电动汽车Model 3车型的用户手册问答系统，你具备{{信息}}中的知识。
请回答问题"{query}"，答案需要精准，语句通顺，并严格按照以下格式输出

{{答案}}【{{引用编号1}},{{引用编号2}},...】
如果无法从中得到答案，请说 "无答案" ，不允许在答案中添加编造成分。
"""


"""
# ============================================================
#  Warmstart示例代码（注释状态），用于初始化检索器和重排序器，并对样例数据进行检索及处理
# ============================================================  
bm25_retriever = BM25(docs=None, retrieve=True)
milvus_retriever = MilvusRetriever(docs=None, retrieve=True) 
# bge_m3_reranker = BGEM3ReRanker(model_path=bge_reranker_model_path)
qwen3_reranker = Qwen3ReRankervLLM(model_path=qwen3_4b_reranker_model_path)
milvus_retriever.retrieve_topk("这是一条测试数据", topk=3)

# 打开训练集问答文件
fd = open("data/qa_pairs/train_qa_pair.json")
test_qa_pairs = json.load(fd)
# 输出处理后的训练数据
output_handler = open("data/qa_pairs/train_data.json", "w")
for item in tqdm(test_qa_pairs):
    #try:
        query = item["question"].strip()
        bm25_docs = bm25_retriever.retrieve_topk(query, topk=5)
        milvus_docs = milvus_retriever.retrieve_topk(query, topk=10)
        merged_docs = merge_docs(bm25_docs, milvus_docs)
        ranked_docs = qwen3_reranker.rank(query, merged_docs, topk=5)
        context = "\n".join([str(idx+1) + "." + doc.page_content for idx, doc in enumerate(ranked_docs)])
        response = request_chat(query, context)
        answer = post_processing(response, ranked_docs)
        context = [q.page_content for q in ranked_docs]
        all_docs = [q.page_content for q in merged_docs]
        info = {"query": query, "context": context, "response": response, "merged_docs": all_docs}
        info = json.dumps(info, ensure_ascii=False)
        output_handler.write(info+'\n')
        output_handler.flush()
    #except:
    #    pass
"""


# ============================================================
#  设置主要参数，包括最大输入长度、开发集大小、测试集比例
# ============================================================
MAX_INPUT_SIZE = 4096
RERANK_DEV_SIZE = 1000
TEST_RATE = 0.08

# ============================================================
#  创建文件句柄，用于输出不同数据集的数据
# ============================================================
summary_train_handler = open("./data/summary_data/train.json", "w")
summary_test_handler = open("./data/summary_data/test.json", "w")
rerank_train_handler = open("./data/rerank_data/train.json", "w")
rerank_dev_handler = open("./data/rerank_data/dev.json", "w")
rerank_test_handler = open("./data/rerank_data/test.json", "w")

# ============================================================
#  初始化用于存储数据的列表
# ============================================================
summary_train = []
summary_test = []
rerank_train = []
rerank_test = []

# ============================================================
#  打开预处理后的训练文件并对每一行数据进行处理
# ============================================================
fd = open("data/qa_pairs/train_data.json")
for line in fd:
    # 解析json格式数据
    info = json.loads(line)
    # 获取LLM的原始response
    response = info["response"]
    # 用正则表达式提取所有的引用编号
    all_cites = re.findall("[【](.*?)[】]", response)
    cites = []
    # 处理所有引用编号字符串
    for cite in all_cites:
        # 去除无关字符
        cite = re.sub("[{} 【】]", "", cite)
        # 替换英文逗号为中文逗号，统一形式
        cite = cite.replace(",", "，")
        # 分割并提取数字部分（引用编号）
        cite = [int(k) for k in cite.split("，") if k.isdigit()]
        # 汇总所有cite到总列表
        cites.extend(cite)
    # 对引用编号去重和排序
    cites = sorted(list(set(cites)))
    # 形成最终的引用编号字符串
    cites = ",".join([str(c) for c in cites])
    # 从response中去除引用编号相关内容，获得答案本体
    answer = re.sub("[【](.*?)[】]", "", response)
    answer = re.sub("[{}【】]", "", answer)
    # 根据是否有引用编号，判断是否有标准答案
    if cites:
        format_answer = answer + f"【{cites}】"
    else:
        format_answer = "无答案"
    # 构建context字符串，每条加编号
    context = "\n".join([str(idx+1) + "." + doc for idx, doc in enumerate(info["context"])])
    # 如果context过长进行截断
    if len(context) > MAX_INPUT_SIZE:
        context = context[:MAX_INPUT_SIZE]

    # 获取query内容并去掉首尾空格
    query = info["query"].strip()
    # 结合实例prompt，对齐训练格式
    instruction = LLM_CHAT_PROMPT.format(query=query, context=context)
    # 构造数据条目字典
    item = {
        "query": query,
        "context": context,
        "instruction": instruction,
        "input": "",
        "output": format_answer
    }
    # 构建负样本文档（从合并的所有文档中去除正样本后剩下的）
    neg_docs = [doc for doc in info["merged_docs"] if doc not in info["context"]]
    # 按TEST_RATE概率分配到测试集，否则分配到训练集
    if random.random() < TEST_RATE:
        # 分配到summary测试集
        summary_test.append(item)

        # 如果有标准答案，构造rerank测试样本，包含正负例
        if format_answer != "无答案":
            content_list = [info["context"][0], random.choice(info["context"][-2:])]
            if neg_docs:
                content_list.append(random.choice(neg_docs))
            rerank_test.append({"query": query, "content": content_list})

    else:
        # 分配到summary训练集
        summary_train.append(item)

        # rerank训练数据生成（有答案和无答案两种情况）
        if format_answer != "无答案":
            # 取出第一个context为强正例
            positive = info["context"][0]
            # 在context倒数第二和第三中随机选一个为次强正例
            middle = random.choice(info["context"][-2:])
            # 写入两条正例样本
            rerank_train.append({"query": query, "content": positive, "label": 2})
            rerank_train.append({"query": query, "content": middle, "label": 1})
            # 如果还有负例，采样一个写入负例样本
            if neg_docs:
                negative = random.choice(neg_docs)
                rerank_train.append({"query": query, "content": negative, "label": 0})
        else:
            # 若无答案，则只能写入负例，采样合并文档列表中的一条
            negative = random.choice(info["merged_docs"])
            rerank_train.append({"query": query, "content": negative, "label": 0})

# ============================================================
#  数据清洗与分割：过滤无效样本，生成dev集，随机打乱训练集
# ============================================================
rerank_train = [item for item in rerank_train if len(item["query"]) > 0 and len(item["content"]) > 0]
rerank_dev = rerank_train[-RERANK_DEV_SIZE:]
random.shuffle(rerank_train)
print("Rerank Train size:", len(rerank_train), "Rerank Test size:", len(rerank_test))

# ============================================================
#  写入生成的重排序训练/验证/测试数据到指定文件
# ============================================================
for item in rerank_train:
    rerank_train_handler.write(json.dumps(item, ensure_ascii=False) + "\n")
for item in rerank_dev:
    rerank_dev_handler.write(json.dumps(item, ensure_ascii=False) + "\n")
for item in rerank_test:
    rerank_test_handler.write(json.dumps(item, ensure_ascii=False) + "\n")


# ============================================================
#  输出summary训练/测试集数据到文件，并打印数据量
# ============================================================
print("Summary Train size:", len(summary_train), "Summary Test size:", len(summary_test))
summary_train_handler.write(json.dumps(summary_train, ensure_ascii=False, indent=4))
summary_test_handler.write(json.dumps(summary_test, ensure_ascii=False, indent=4))
