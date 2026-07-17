# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   Python模块导入：导入必要的库与功能
# ============================================================  
import os
# 加载操作系统相关模块

import pickle
# 导入pickle用于对象的序列化和反序列化

import jieba
# 导入jieba用于中文分词

import hashlib
# 导入hashlib用于生成唯一ID

from langchain.schema import Document
# 从langchain.schema导入Document用于文档结构定义

from langchain_community.retrievers import BM25Retriever
# 导入BM25Retriever作为检索器

from src.constant import bm25_pickle_path, stopwords_path
# 导入自定义常量文件中的路径配置

# ============================================================
#   读取停用词列表，预处理停用词
# ============================================================  
with open(stopwords_path) as fd:
    # 打开停用词文件
    tokens = fd.readlines()
    # 读取所有停用词内容
    _stopwords = [t.strip() for t in tokens]
    # 去除换行，得到完整停用词列表

# ============================================================
#   BM25检索器的实现类定义
# ============================================================  
class BM25(object):
    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  初始化方法，构建文档集与BM25知识库                     */
    # /*└─────────────────────────────────────────────────────────┘*/
    def __init__(self, docs, retrieve=False):
        # 创建待编码文档集
        self.documents = docs 

        # 初始化BM25的知识库
        self.retriever = self.get_BM25_retriever(retrieve=retrieve)



    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  获取BM25检索器对象，如果存在则加载，否则创建           */
    # /*└─────────────────────────────────────────────────────────┘*/
    def get_BM25_retriever(self, retrieve):
        """
        获取BM25检索器，如果已经存在则加载，否则创建并持久化
        """
        if retrieve and os.path.exists(bm25_pickle_path):
            # 如果需要检索，且pickle文件存在，则加载持久化的检索器
            bm25_retriever = pickle.load(open(bm25_pickle_path, 'rb'))
        else:
            # 否则重新基于当前文档构建新的检索器
            bm25_retriever = BM25Retriever.from_documents(self.documents, preprocess_func=self.tokenize)
            # 并将新检索器对象进行持久化保存
            pickle.dump(bm25_retriever, open(bm25_pickle_path, 'wb'))
        # 返回BM25检索器对象
        return bm25_retriever


    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  使用jieba进行中文文本分词，移除停用词                   */
    # /*└─────────────────────────────────────────────────────────┘*/
    def tokenize(self, text):
        """
        使用jieba进行中文分词
        """
        tokens = jieba.lcut(text)
        # 利用jieba对文本进行分词
        return [t for t in tokens if t not in _stopwords]
        # 过滤停用词后返回分词结果


    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  检索并返回得分最高的topk个文档                         */
    # /*└─────────────────────────────────────────────────────────┘*/
    def retrieve_topk(self, query, topk=10):
        # 获得得分在topk的文档和分数
        self.retriever.k = topk
        # 设置检索的topk参数
        # query_tokens = jieba.cut_for_search(query)
        # query_tokens_filter = [t for t in query_tokens if t not in _stopwords]
        # query = " ".join(query_tokens_filter)
        ans_docs = self.retriever.get_relevant_documents(query)
        # 获取与查询相关度最高的文档列表
        return ans_docs


# ============================================================
#   主程序测试模块（仅在直接运行时生效）
# ============================================================  
if __name__ == "__main__":
    texts = ["打开车窗", "空调加热", "加热座椅"]
    # 定义简单文本作为测试数据
    docs = []
    # 构造文档对象列表
    for text in texts:
        unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
        # 生成唯一标识
        metadata = {"unique_id": unique_id}
        # 构建元数据
        docs.append(Document(page_content=text, metadata=metadata))
        # 根据内容与元数据生成Document对象
    bm25 = BM25(docs)
    # 用样本文档初始化BM25检索器
    bm25_res = bm25.retrieve_topk("座椅加热", 3)
    # 检索与“座椅加热”相关top3文档
    print(bm25_res)
    # 输出检索结果

