# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入标准库以及依赖包
# ============================================================  

# 导入random用于随机抽取样本
import random
# 导入json用于处理数据的序列化和反序列化
import json
# 导入requests用于HTTP请求
import requests
# 导入os用于文件等操作
import os
# 导入pickle用于对象的序列化和反序列化
import pickle
# 导入List用于类型注解
from typing import List

# 从常量模块导入clean_docs_path（未被实际使用）
from src.constant import clean_docs_path


# ============================================================
#   定义分块服务的URL
# ============================================================  
# 本地分块API地址
URL = "http://0.0.0.0:6000/v1/semantic-chunks"

# ============================================================
#   定义请求服务的函数
# ============================================================  
# 按语义分块请求API
def request_semantic_chunk(sentences, group_size):
    # 设置请求头为json格式
    headers = {
        "Content-Type":"application/json"
    }
    # 构造请求体payload，包含句子和分组大小
    payload = json.dumps({
        "sentences": sentences,
        "group_size": group_size
    })
    try:
        # 调用POST请求接口
        response = requests.post(
            URL,
            headers=headers,
            data=payload
        )
        # 解析返回结果，提取分块内容
        res = response.json()
        text = res["chunks"]
    except Exception as e:
        # 出现异常时打印错误并直接返回原始句子
        print(f"call reject failed:{e}")
        text = sentences
    # 返回分块结果
    return text

# ============================================================
#   主程序入口，脚本测试用例
# ============================================================  
if __name__ == '__main__':
    # 加载清洗后的文档对象列表
    data = pickle.load(open("data/processed_docs/clean_docs.pkl", "rb"))
    # 随机抽取10个索引
    index = random.sample(range(len(data)), 10)
    # 遍历随机选取的文档
    for idx in index:
        # 取出文档内容
        doc = data[idx].page_content
        print(f"原文本：{doc}")
        print("="*100)
        # 调用语义分块API
        res = request_semantic_chunk(doc, 10)
        # 打印分割线
        print("="*100)
        # 打印分块结果
        for r in res:
            print(f"分块结果：{r}")
            print("="*100)
        
        
        if input("继续吗？(y/n): ") == "n":
            break


