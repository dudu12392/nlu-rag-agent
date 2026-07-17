# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入相关依赖库和模块
# ============================================================  
# 导入gc进行垃圾回收
import gc
# 导入正则表达式模块
import re
# 导入系统模块
import sys
# 导入数学计算模块
import math
# 导入requests用于http请求
import requests
# 导入uvicorn用于启动FastAPI
import uvicorn
# 导入torch用于GPU相关操作
import torch
# 导入pandas用于数据处理
import pandas as pd
# 导入异步上下文管理器
from contextlib import asynccontextmanager
# 类型提示相关
from typing import List, Literal, Optional, Tuple, Union
# 导入FastAPI框架及异常处理
from fastapi import FastAPI, HTTPException
# 导入CORS中间件
from fastapi.middleware.cors import CORSMiddleware
# 导入pydantic模型类
from pydantic import BaseModel, Field
# 导入SSE模块
from sse_starlette.sse import EventSourceResponse
# 导入sentence-transformers用于文本向量生成
from sentence_transformers import SentenceTransformer
# 导入层次聚类
from sklearn.cluster import AgglomerativeClustering
# 导入常量
from src import constant

# ============================================================
#   GPU显存清理与全局变量
# ============================================================
# GC垃圾回收，释放内存
gc.collect()
# 如果使用CUDA，手动清理GPU显存缓存
torch.cuda.empty_cache()
# 判断当前是否有可用的GPU，如果有则使用CUDA，否则用CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# 定义分块的最小字符数，例如句子拼接后不足这个长度会继续合并
_min_chunk_size = 50
# 定义文档分割处理的最小输入长度，过短文本可能不分块
_min_doc_size = 256 


# ============================================================
#   FastAPI生命周期管理，负责在应用关闭时释放显存资源
# ============================================================  
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    An asynchronous context manager for managing the lifecycle of the FastAPI app.
    It ensures that GPU memory is cleared after the app's lifecycle ends.
    """
    # 应用启动yield
    yield
    # 如果有GPU，清理显存防止显存泄漏
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

# ============================================================
#   FastAPI应用初始化及跨域配置
# ============================================================  
# 创建FastAPI实例，设置生命周期管理
app = FastAPI(lifespan=lifespan)

# 添加CORS（跨域资源共享）中间件，允许所有来源调用API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
#   定义请求和返回的数据格式（Pydantic模型）
# ============================================================  
# 语义分组请求体，包含原始文本和分组大小
class SemanticRequest(BaseModel):
    sentences: str
    group_size: Optional[int] = 5

# 分块返回体，chunks返回分组后文本列表
class ChunkResponse(BaseModel):
    chunks: List[str]

# ============================================================
#   分块核心API，按语义相似性自动聚类
# ============================================================  
# 定义HTTP POST接口，路由/v1/semantic-chunks，返回ChunkResponse
@app.post("/v1/semantic-chunks", response_model=ChunkResponse)
async def create_chat_completion(request: SemanticRequest):
    """将句子按语义相似性分组

    Args:
        sentences: 待分组的句子列表
        group_size: 每组的目标最大句子数（实际可能略多）

    Returns:
        合并后的分组文本列表

    Raises:
        HTTPException: 当输入参数不合法时
    """

    # 声明全局embedding_model变量
    global embedding_model

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  参数校验，group_size须为正整数                      */
    # /*└─────────────────────────────────────────────────────────┘*/
    if request.group_size < 1:
        raise HTTPException(status_code=400, detail="Invalid request")

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  数据太短时直接整体返回                               */
    # /*└─────────────────────────────────────────────────────────┘*/
    if len(request.sentences) <= _min_doc_size:
        return ChunkResponse(chunks=[request.sentences])

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  若文本中包含标题结构则以'###'为分界先切分            */
    # /*└─────────────────────────────────────────────────────────┘*/
    split_docs = re.split(f'(###)', request.sentences) 
    split_docs = [k for k in split_docs if k.strip()]
    if split_docs[0] == "###":
        split_docs = [''.join(split_docs[i:i+2]) for i in range(0, len(split_docs), 2)]
    else:
        split_docs = [split_docs[0]] + [''.join(split_docs[i:i+2]) for i in range(1, len(split_docs), 2)]

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  如果上述分割得到多个块，直接返回这些分块             */
    # /*└─────────────────────────────────────────────────────────┘*/
    if len(split_docs) > 1:
        return ChunkResponse(chunks=split_docs)

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  否则采用双换行切分得到最小单元                       */
    # /*└─────────────────────────────────────────────────────────┘*/
    split_docs = request.sentences.split("\n\n")

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  分块数不足group_size时，直接返回，不做聚类            */
    # /*└─────────────────────────────────────────────────────────┘*/
    if len(split_docs) <= request.group_size:
        return ChunkResponse(chunks=split_docs)

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  根据group_size动态计算聚类数量，向上取整              */
    # /*└─────────────────────────────────────────────────────────┘*/
    n_clusters = max(1, math.ceil(len(split_docs) / request.group_size))

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  文本生成嵌入向量，便于后续聚类运算(GPU加速)          */
    # /*└─────────────────────────────────────────────────────────┘*/
    embeddings = embedding_model.encode(split_docs)

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  利用余弦距离进行层次聚类，算法为平均链接              */
    # /*└─────────────────────────────────────────────────────────┘*/
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",  # 使用余弦距离
        linkage="average",  # 使用平均链接算法
        compute_full_tree="auto"
    )

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  聚类过程：失败时报400异常，返回错误信息               */
    # /*└─────────────────────────────────────────────────────────┘*/
    try:
        labels = clustering.fit_predict(embeddings)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Clustering failed: {str(e)}")

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  聚类结果转DataFrame，便于按标签聚合                   */
    # /*└─────────────────────────────────────────────────────────┘*/
    df = pd.DataFrame({"sentence": split_docs, "label": labels})

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  每个聚类标签下的句子拼成一个大块文本                 */
    # /*└─────────────────────────────────────────────────────────┘*/
    result = (df.groupby("label", sort=True)['sentence']
              .agg(lambda x: " ".join(x))
              .to_dict())

    # ============================================================
    #   合并误切分的小块，避免太短内容碎片
    # ============================================================
    docs = list(result.values())
    merged_docs = []
    index = 0
    while index < len(docs):
        cur_doc = docs[index]
        plus = 1
        for sub_idx in range(index+1, len(docs)):
            if len(docs[sub_idx]) < _min_chunk_size:
                cur_doc += docs[sub_idx]
                plus += 1
            else:
                break
        index += plus
        merged_docs.append(cur_doc)

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  返回最终语义聚类和合并后文本块列表                   */
    # /*└─────────────────────────────────────────────────────────┘*/
    return ChunkResponse(chunks=merged_docs)

# ============================================================
#   主函数：加载嵌入模型并启动API服务
# ============================================================
if __name__ == "__main__":
    # 加载sentence-transformer嵌入模型
    embedding_model = SentenceTransformer(constant.m3e_small_model_path)
    # 启动uvicorn服务，监听6000端口
    uvicorn.run(app, host="0.0.0.0", port=6000, workers=1)
