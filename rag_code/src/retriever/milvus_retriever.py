# ============================================================
#   导入依赖，常量定义，以及初始化全局对象
# ============================================================  

# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# 导入时间模块
import time
# 导入哈希计算模块
import hashlib
# 导入pandas模块
import pandas as pd
# 导入Milvus相关API和数据结构
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
    AnnSearchRequest,
    RRFRanker,
    WeightedRanker
)
# 导入langchain文档结构
from langchain_core.documents import Document
# 导入BGE模型embedding函数
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
# 导入BGE rerank函数
from pymilvus.model.reranker import BGERerankFunction

# 导入自定义图片字段
from src.fields.manual_images import ManualImages
# 导入项目级常量
from src.constant import test_doc_path, bge_m3_model_path, milvus_db_path
# 导入数据库配置
from src.client.mongodb_config import MongoConfig

# 定义每批次写入的embedding量
EMB_BATCH = 50
# 定义最大文本长度
MAX_TEXT_LENGTH = 512 
# 定义ID最大长度
ID_MAX_LENGTH = 100
# 定义集合(collection)名称
COL_NAME = "hybrid_bge_m3" 

# 获取MongoDB集合对象
mongo_collection = MongoConfig.get_collection("manual_text")
# 连接Milvus服务
connections.connect(uri=milvus_db_path)
# 初始化BGE-M3嵌入模型
embedding_handler = BGEM3EmbeddingFunction(model_name=bge_m3_model_path, device="cuda")


# ============================================================
#   向量数据库检索器主类定义
# ============================================================  
class MilvusRetriever:
    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  初始化方法: 构建collection表结构，创建索引和加载集合    */
    # /*└─────────────────────────────────────────────────────────┘*/
    def __init__ (self, docs, retrieve=False):
        # 定义Milvus表字段结构列表
        fields = [
            # 构建查询ID，primary key
            FieldSchema(name="unique_id", dtype=DataType.VARCHAR, is_primary=True, max_length=ID_MAX_LENGTH),
            # 存储原文，dense vector和sparse vector
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=MAX_TEXT_LENGTH),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=embedding_handler.dim["dense"]),
        ]
        # 构建collection schema
        schema = CollectionSchema(fields)

        # 检查是否需要重建Milvus collection，若非仅检索且已存在collection则删除重建
        if not retrieve and utility.has_collection(COL_NAME):
            Collection(COL_NAME).drop()
        # 初始化Collection对象并设置强一致性
        self.col = Collection(COL_NAME, schema, consistency_level="Strong")

        # 定义稀疏和稠密索引参数
        sparse_index = {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"}
        dense_index = {"index_type": "AUTOINDEX", "metric_type": "IP"}
        # 创建稀疏索引
        self.col.create_index("sparse_vector", sparse_index)
        # 创建稠密索引
        self.col.create_index("dense_vector", dense_index)
        # 加载collection进内存，便于后续向量检索
        self.col.load()

        # 如果是非检索阶段，先构建索引并批量插入数据
        if not retrieve:
            self.save_vectorstore(docs)

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  向量存储方法: 批量写入文档向量到Milvus数据库           */
    # /*└─────────────────────────────────────────────────────────┘*/
    def save_vectorstore(self, docs: list[str]): 
        # 提取所有文档内容作为原始文本
        raw_texts = [doc.page_content for doc in docs]
        # 提取所有文档的唯一ID
        unique_ids = [doc.metadata["unique_id"] for doc in docs]

        # 计算所有文本的embedding（稀疏+稠密）
        texts_embeddings = embedding_handler(raw_texts)

        # 按batch批量插入embedding及元数据
        for i in range(0, len(docs), EMB_BATCH):
            batched_entities = [
                unique_ids[i : i + EMB_BATCH],
                raw_texts[i : i + EMB_BATCH],
                texts_embeddings["sparse"][i : i + EMB_BATCH],
                texts_embeddings["dense"][i : i + EMB_BATCH],
            ]
            self.col.insert(batched_entities)
        # 控制台输出插入数据量
        print("索引构建完成，插入了{}条数据:".format(self.col.num_entities))

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  稠密向量检索：仅基于dense embedding进行检索            */
    # /*└─────────────────────────────────────────────────────────┘*/
    def dense_search(self, query_dense_embedding, limit):
        # 设置检索参数（使用内积测度）
        search_params = {"metric_type": "IP", "params": {}}
        # 对dense向量字段进行搜索
        res = self.col.search(
            [query_dense_embedding],
            anns_field="dense_vector",
            limit=limit,
            output_fields=["unique_id", "text"],
            param=search_params,
        )
        return res

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  稀疏向量检索：仅基于sparse embedding进行检索            */
    # /*└─────────────────────────────────────────────────────────┘*/
    def sparse_search(self, query_sparse_embedding, limit):
        # 设置检索参数（使用内积测度）
        search_params = {
            "metric_type": "IP",
            "params": {},
        }
        # 对sparse向量字段进行搜索
        res = self.col.search(
            [query_sparse_embedding],
            anns_field="sparse_vector",
            limit=limit,
            output_fields=["unique_id", "text"],
            param=search_params,
        )
        return res

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  混合检索：支持稠密和稀疏向量联合召回，提升检索准确度   */
    # /*└─────────────────────────────────────────────────────────┘*/
    def hybrid_search(
        self,
        query_dense_embedding,
        query_sparse_embedding,
        sparse_weight=1.0,
        dense_weight=1.0,
        limit=10,
    ):
        # 配置稠密检索参数及请求对象
        dense_search_params = {"metric_type": "IP", "params": {}}
        dense_req = AnnSearchRequest(
            [query_dense_embedding], "dense_vector", dense_search_params, limit=limit
        )
        # 配置稀疏检索参数及请求对象
        sparse_search_params = {"metric_type": "IP", "params": {}}
        sparse_req = AnnSearchRequest(
            [query_sparse_embedding], "sparse_vector", sparse_search_params, limit=limit
        )
        # 采用RRF重排序融合结果，也可切换weighted打分融合
        # rerank = WeightedRanker(sparse_weight, dense_weight)
        rerank = RRFRanker()
        # 混合检索并返回结果
        res = self.col.hybrid_search(
            [sparse_req, dense_req],
            rerank=rerank,
            limit=limit,
            output_fields=["unique_id", "text"]
        )
        return res

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  对外检索入口：根据query抽取embedding并召回topk文档     */
    # /*└─────────────────────────────────────────────────────────┘*/
    def retrieve_topk(self, query, topk=10):
        # 记录检索耗时起点
        t1 = time.time()
        # 抽取query的embedding 
        query_embeddings = embedding_handler.encode_queries([query])

        # 使用hybrid_search检索Topk候选文档
        hybrid_results = self.hybrid_search(
            query_embeddings["dense"][0],
            query_embeddings["sparse"][[0]],
            sparse_weight=0.7,
            dense_weight=1.0,
            limit=topk
        )[0]

        # 关联mongo数据，补全文档metadata
        related_docs = []
        for result in hybrid_results:
            search_res = mongo_collection.find_one({"unique_id": result["id"]})
            #images_list = []
            #for image in search_res["metadata"]["images_info"]:
            #    images_list.append(ManualImages(**image))
            #search_res["metadata"]["images_info"] =  images_list 
            doc = Document(page_content=search_res["page_content"], metadata=search_res["metadata"])
            related_docs.append(doc)

        return related_docs 

# ============================================================
#   测试主入口：读取测试数据并试运行
# ============================================================  
if __name__ == "__main__":
    # 加载测试文本数据
    texts = [k for k in open(test_doc_path).readlines()]
    # 构造document列表结构
    docs = []
    for text in texts:
        # 计算唯一ID
        unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
        metadata = {"unique_id": unique_id}
        docs.append(Document(page_content=text, metadata=metadata))
    # 初始化MilvusRetriever并新建索引
    retriever = MilvusRetriever(docs)
    # 测试用检索query
    query = "Model3支持的钥匙类型"
    # 检索Top2文档
    results = retriever.retrieve_topk(query, 2)
    # 打印结果
    for res in results:
        print(res)
        print("="*100)

