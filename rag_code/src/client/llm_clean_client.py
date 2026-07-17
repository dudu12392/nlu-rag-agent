# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入所需模块
# ============================================================

# 导入操作系统相关模块，用于环境变量等操作
import os
# 导入JSON模块，进行数据序列化与反序列化
import json
# 导入正则表达式模块，用于字符串处理（稍后可能用到）
import re
# 导入requests库，用于发送HTTP请求（当前没用到）
import requests
# 导入OpenAI官方API库，用于调用大语言模型接口
from openai import OpenAI
# 导入并发库，实现多线程并行处理
import concurrent.futures
# 导入进度条，可视化显示任务进度
from tqdm import tqdm
# 导入more_itertools的divide函数，将文档分组
from more_itertools import divide
# 导入LangChain的Document对象，规范文档结构
from langchain_core.documents import Document

# ============================================================
#   参数和常量配置
# ============================================================

# 定义最大线程并发数
MAX_WORKERS = 20

# 定义LLM清洗用的prompt模板
LLM_CLEAN_PROMPT = """
你是一个专业的文档整理助手，负责对汽车用户手册中的内容进行整理和总结。请根据以下要求对文档进行处理：

1. **让句子变得更加通顺**：重新整合句子、段落，去除一些不必要的符号，例如换行符等。
2. **按标题归类整理**：按照文档的语义关系，把属于同一个标题下的文档做归类合并, 记住标题要用markdown的形式加粗，例如###。

请根据以下文档内容进行整理：
{}
整理后的输出：
"""

# ============================================================
#   初始化 LLM 客户端
# ============================================================

# 实例化OpenAI客户端，使用环境变量中的API Key和Base URL
llm_client = OpenAI(
    api_key=os.environ['DOUBAO_API_KEY'],
    base_url=os.environ['DOUBAO_BASE_URL']
)

# ============================================================
#   封装LLM对话请求函数
# ============================================================

# 与LLM进行聊天/清洗等交互，用于处理单个文档
def chat(doc, model="ep-20250206092527-ms2qn"):

    # 构建请求头，包含API Key和Content-Type
    headers = {
        "Authorization": os.environ["DOUBAO_API_KEY"],
        "Content-Type": "application/json"
    }

    # 调用llm_client的chat.completions.create方法，发送清洗任务
    completion = llm_client.chat.completions.create(
        model=os.environ["DOUBAO_MODEL_NAME"],
        messages=[
            {"role": "user", "content": doc}
        ],
        top_p=0,
        temperature=0.001
    )
    # 取出LLM返回的结果内容文本
    result = completion.choices[0].message.content

    # 返回清洗后的文本结果
    return result

# ============================================================
#   LLM批量清洗主函数（并发）
# ============================================================

# 批量调用LLM，对每一份文档做清洗整理，支持多线程加速
def request_llm_clean(docs):
    # 保存清洗后的doc对象列表
    clean_docs = []
    # 建立unique_id到doc对象的映射，方便后续取元数据
    docs_mapping = {doc.metadata['unique_id']: doc for doc in docs}
    # 按线程数将待清洗文档分组，提升并发效率
    docs_groups = [list(group) for group in divide(MAX_WORKERS, docs)]
    # 遍历每一组（即每一个线程批次）
    for groups in docs_groups:
        # 用线程池并发处理本组文档，线程数最大为MAX_WORKERS
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交每个doc内容到chat函数，启动并发
            futures = {doc.metadata['unique_id']: executor.submit(chat,
                LLM_CLEAN_PROMPT.format(doc.page_content)) for doc in groups}

            # 遍历future结果，依次收集各线程的清洗输出
            for unique_id in tqdm(futures):
                # 取对应future对象
                future = futures[unique_id]
                # 等待线程运行结束，获得结果
                result = future.result()
                # 如果返回None跳过
                if result is None:
                    continue
                # 构造新的Document对象，内容为result，元数据继承原有doc
                clean_docs.append(
                   Document(page_content=result, metadata=docs_mapping[unique_id].metadata) 
                )
    # 返回所有已清洗的文档列表
    return clean_docs

# ============================================================
#   主程序入口/单独调试用
# ============================================================

# 若本文件被直接运行（而非import），则执行下面代码
if __name__ == "__main__":
    # 读入示例文档文本，将所有行拼接成一个字符串doc
    doc = "".join(open("./data/ut/test_docs.txt").readlines())
    # 调用chat函数做LLM清洗
    res = chat(LLM_CLEAN_PROMPT.format(doc))
    # 打印返回的清洗结果
    print(res)
    with open("./data/ut/test_docs_clean.txt", "w") as f:
        f.write(res)
