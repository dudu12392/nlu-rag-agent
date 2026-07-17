# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入相关第三方库
# ============================================================

# 正则表达式，用于文本处理
import re
# fitz为PyMuPDF库，用于PDF解析
import fitz
# json用于序列化和反序列化
import json
# copy用于对象深拷贝
import copy
# hashlib用于生成唯一hash值
import hashlib
# tiktoken用于文本分词和token计数
import tiktoken
# tqdm用于进度条显示
from tqdm import tqdm
# langchain核心文档类
from langchain_core.documents import Document
# langchain分块方法
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pymongo的Collection类型
from pymongo.collection import Collection
# typing扩展：List类型
from typing_extensions import List

# ============================================================
#   导入项目内自定义模块及相关配置
# ============================================================

# 常量配置
from src import constant
# 手册图片结构体
from src.fields.manual_images import ManualImages
# 手册信息结构体，用于Mongo存储
from src.fields.manual_info_mongo import ManualInfo
# MongoDB配置
from src.client.mongodb_config import MongoConfig
# 图像处理相关函数
import src.parser.image_handler as image_handler
# 语义切分接口
from src.client.semantic_chunk_client import request_semantic_chunk

# ============================================================
#   全局参数及TextSplitter设置
# ============================================================

# 设置单块最大字符长度
_chunk_size = 256
# 设置块间重叠字符数
_chunk_overlap = 50
# 过滤掉前面和后面的页码范围
_min_filter_pages = 4
_max_filter_pages = 247
# 语义组切分的默认组数
_semantic_group_size = 10
# 父块最大字符限制
_max_parent_size = 512
# 保留页面内容，下方去除部分像素高度
_page_clip = 50
# 设置分词器
encoding = tiktoken.get_encoding("cl100k_base")
# 获取MongoDB集合对象
manual_text_collection: Collection = MongoConfig.get_collection("manual_text")
# PDF文件路径
file_path = constant.pdf_path

# ============================================================
#   初始化TextSplitter（递归字符切分器）
# ============================================================

# 实例化递归字符分割器，用于后续文本分块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=_chunk_size,
    chunk_overlap=_chunk_overlap,
    # 指定分隔优先级，优先两个换行，再其次单换行
    separators=["\n\n", "\n"],
    # 使用tiktoken分词计数长度
    length_function=lambda text: len(encoding.encode(text))
)

# ============================================================
#   文本预处理部分（句子分割、PDF加载与分块）
# ============================================================

# 句子级分割，按中英文标点拆分句子
def sentence_split(text: str) -> list[str]:
    """按中文/英文标点切句"""
    # 正则按句末标点分割并去除首尾空格
    sentences = re.split(r'(?<=[。\n\t])+', text.strip())
    return [s.strip() for s in sentences if s.strip()]

# ============================================================
#   加载PDF，提取页面原文内容和图片并生成原始文档对象
# ============================================================

def load_pdf() -> list[Document]:
    # 加载PDF文件
    pdf = fitz.open(file_path)
    # 用于存原始文档段落
    raw_docs = []

    # 遍历每页进度条
    for idx, page_num in enumerate(tqdm(range(len(pdf)))):
        # 过滤掉封面目录页和最后多余页
        if idx < _min_filter_pages or idx > _max_filter_pages:
            continue

        # 加载当前页对象
        page = pdf.load_page(page_num)
        # 去掉下部内容（如页脚）
        crop = fitz.Rect(0, 0, page.rect.width, page.rect.height-_page_clip)
        # 提取截断区域的文本内容
        text = page.get_text(clip=crop)


        # 获取该页所有图片
        images = page.get_images(full=True)
        # 用于存放图片结构体列表（TODO 小问题）
        manual_images_list: List[ManualImages] = []
        # 遍历所有图片
        for img_index, img in enumerate(images):
            # 图片处理函数，返回ManualImages对象
            manual_image: ManualImages = image_handler.handle_image(img, img_index, page)
            # 如果图片合法，则序列化为dict追加到图片列表
            if manual_image:
                manual_images_list.append(json.loads(manual_image.json()))

        # 若该页有正文内容
        if text.strip():
            # 生成唯一文本ID
            unique_id = hashlib.md5(text.encode('utf-8')).hexdigest()
            # 构建元数据
            metadata = {
                "unique_id": unique_id,
                "source": file_path,
                "page": page_num + 1,
                "images_info": manual_images_list
            }

            # 构造Document对象，将内容和元数据一同保存
            raw_docs.append(Document(page_content=text, metadata=metadata))

    # 返回所有原始页面原始块
    return raw_docs

# ============================================================
#   句子级+语义感知切分，将文档进一步分块
# ============================================================

def texts_split(raw_docs: list[Document]) -> list[Document]:
    """句子级 + 语义感知切分"""
    # 所有切分后doc归集
    all_split_docs = []

    # tqdm进度显示每个原始块
    for doc in tqdm(raw_docs):

        # 用语义Chunk服务对当前文本分块，返回组块列表
        grouped_chunks = request_semantic_chunk(doc.page_content, group_size=_semantic_group_size)

        # ========= 父doc(以语义Chunk为单位) =========
        parent_docs = []
        for group in grouped_chunks:
            # 父doc唯一ID由文本hash生成
            parent_id = hashlib.md5(group.encode('utf-8')).hexdigest()
            # 拷贝上一层元数据
            parent_metadata = copy.deepcopy(doc.metadata)
            parent_metadata["unique_id"] = parent_id 
            # 构造父文档对象
            parent_doc = Document(page_content=group, metadata=parent_metadata)
            # 保存父文档对象
            parent_docs.append(parent_doc)
            # 如果父chunk长度较短直接存入主列表
            if len(group) < _max_parent_size:
                all_split_docs.append(parent_doc)
        # 父doc批量保存到mongo
        save_2_mongo(parent_docs)

        # ========= 子doc(对父chunk再做细粒度切分) =========
        for chunk in parent_docs:
            # 对每个父doc，继续按句子级和overlap切分
            split_docs = text_splitter.create_documents([chunk.page_content], metadatas=[chunk.metadata])
            # 新生成的子块重排序列表
            reid_split_docs = []
            for child_doc in split_docs:
                # 子doc唯一ID由内容hash生成
                child_id = hashlib.md5(child_doc.page_content.encode('utf-8')).hexdigest()
                # 如果子块内容和父内容完全一致则跳过防止冗余
                if child_doc.page_content == chunk.page_content:
                    continue
                # 细粒度子文档继承父元数据加unique_id与parent_id
                child_metadata = copy.deepcopy(chunk.metadata)
                child_metadata["unique_id"] = child_id
                child_metadata["parent_id"] = chunk.metadata["unique_id"]
                # 封装为Document对象
                reid_child_doc = Document(page_content=child_doc.page_content, metadata=child_metadata)
                # 压入子doc队列
                reid_split_docs.append(reid_child_doc)

            # 每轮对子doc入库
            save_2_mongo(reid_split_docs)
            # 累加入主切分doc总列表
            all_split_docs.extend(reid_split_docs)

    # 返回所有切分后的文档块
    return all_split_docs

# ============================================================
#   保存文档块到MongoDB数据库
# ============================================================

def save_2_mongo(split_docs):
    # 遍历列表中的每个doc对象
    for doc in split_docs:
        # 从 metadata 中提取关键参数
        metadata = doc.metadata

        # 构造唯一性 unique_id
        unique_id = metadata.get("unique_id")
        # 若未生成unique_id则跳过
        if not unique_id:
            continue

        # 创建文档记录对象（转换为Mongo可持久化结构体数据）
        doc_record = ManualInfo(
            unique_id=unique_id,
            page_content=doc.page_content,
            metadata=metadata
        )

        # 更新数据库操作，若已存在则覆盖否则插入
        manual_text_collection.update_one(
            {"unique_id": doc_record.unique_id},
            {"$set": doc_record.model_dump()},
            upsert=True
        )


