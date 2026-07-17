# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   导入模块
# ============================================================
# 导入操作系统相关库
import os
# 导入fitz用于处理PDF和图片
import fitz
# 导入类型注解Tuple
from typing import Tuple
# 导入MongoDB集合相关类
from pymongo.collection import Collection
# 导入List类型
from typing_extensions import List

# ============================================================
#   导入自定义常量和数据结构
# ============================================================
# 常量配置
from src import constant
# 图片元数据结构
from src.fields.manual_images import ManualImages
# MongoDB配置
from src.client.mongodb_config import MongoConfig

# ============================================================
#   全局配置
# ============================================================
# 获取MongoDB图片集合对象
manual_images_collection: Collection = MongoConfig.get_collection("manual_images")
# 图片保存目录
image_save_dir = constant.image_save_dir
# PDF 文件路径
pdf_path = constant.pdf_path

# ============================================================
#   标题判断相关配置
# ============================================================
# 标题特性配置字典
TITLE_PROPERTIES = {
    "min_size": 10,       # 字体最小大小
    "max_lines": 3,       # 最大行数
    "max_length": 30,     # 最大长度
    "bold_weight": 0.7,   # 粗体权重
    "page_clip": 50,      # 页面底部裁剪
    "bottom_size": -200   # 匹配区域下扩
}

# ============================================================
#   图片处理主函数
# ============================================================
def handle_image(img: Tuple, img_index: int, page: fitz.Page) -> ManualImages | None:
    """处理单个图片"""
    # 获取图片在PDF中的xref
    xref = img[0]
    # 从PDF提取图片原始数据
    base_image = page.parent.extract_image(xref)

    # 跳过png格式或极小的图片（如小图标）
    if base_image["ext"] == "png" or base_image["width"] <= 34:
        return None

    # 保存图片到本地并获得图片文件路径
    image_path = save_image(base_image, img_index, page.number)

    # 获取原始图片矩形区域
    img_rect = page.get_image_bbox(img)
    # 获取扩展后的搜索区域
    expanded_rect = get_expanded_rect(img_rect, page.rect)

    # 获取与图片相关的文本块
    related_blocks = get_related_text_blocks(page, expanded_rect, img_rect.y0)
    # 过滤出被判定为标题的文本块
    title_blocks = [text for is_title, text in related_blocks if is_title]

    # 构建手册图片数据结构
    return ManualImages(
        image_path=image_path,
        page=page.number + 1,
        title="\n".join(title_blocks)
    )

# ============================================================
#   图片保存函数
# ============================================================
def save_image(base_image: dict, img_index: int, page_number: int) -> str:
    """保存图片到本地并返回路径"""
    # 构造图片名称
    image_name = f"page{page_number + 1}_img{img_index + 1}.{base_image['ext']}"
    # 拼接图片保存完整路径
    image_path = os.path.join(image_save_dir, image_name)
    # 保存图片二进制数据到文件
    with open(image_path, "wb") as f:
        f.write(base_image["image"])
    # 返回图片的本地路径
    return image_path

# ============================================================
#   获取扩展图片区域函数
# ============================================================
def get_expanded_rect(img_rect: fitz.Rect, page_rect: fitz.Rect) -> fitz.Rect:
    """获取扩展后的搜索区域"""
    # 向下扩展一定像素的图片区域（bottom_size、以及高度调整）
    # expanded = img_rect + (0, -15, 0, img_rect.height * 3)
    expanded = img_rect + (0, TITLE_PROPERTIES["bottom_size"], 0, img_rect.height * 3)
    # 控制扩展区域不能超过页面底部，扣去page_clip防止越界
    expanded[3] = min(expanded[3], page_rect[3] - TITLE_PROPERTIES["page_clip"])
    # 返回和页面的交集区域，保证不会越出页边界
    return expanded.intersect(page_rect)

# ============================================================
#   获取与图片相关的文本块函数
# ============================================================
def get_related_text_blocks(page: fitz.Page, rect: fitz.Rect, img_y: float) -> List[Tuple[bool, str]]:
    """获取与图片相关的文本块"""
    # 存放相关文本块及其是否为标题的元组
    related_blocks = []
    # 遍历当前页的所有文本块
    for block in page.get_text("blocks"):
        # 构造文本块的矩形区域
        block_rect = fitz.Rect(block[:4])
        # 若与扩展区域不相交则跳过
        if not block_rect.intersects(rect):
            continue

        # 获取文本内容并去除首尾空白
        block_text = block[4].strip()
        # 判断文本块是否位于图片之上
        above = block_rect.y1 < img_y
        # 判断该块是否为标题候选块
        is_title_block = is_title_block_candidate(page, block, above)
        # 添加到结果列表
        related_blocks.append((is_title_block, block_text))

    # 返回所有相关文本块及其标题标志
    return related_blocks

# ============================================================
#   判断文本块是否为标题的函数
# ============================================================
def is_title_block_candidate(page: fitz.Page, block: tuple, above: bool) -> bool:
    """判断是否为标题候选块"""
    # 若非正文块或内容为空，则不是标题
    if block[6] != 0 or not block[4].strip():
        return False

    try:
        # 从结构化文本中获取当前块的首行首span用于字体和字体风格分析
        span = page.get_text("dict")["blocks"][block[5]]["lines"][0]["spans"][0]
    except (IndexError, KeyError):
        # 若取值异常则不是标题
        return False

    # 提取文本内容、字体大小、粗体信息
    text = block[4].strip()
    font_size = span["size"]
    is_bold = "bold" in span["font"].lower()

    # 排除以句号、感叹号等符号结尾的文本
    # 排除带句尾标点的文本
    if text.endswith(('.', '。', '!', '！')):
        return False

    # 初始化得分
    # 计分规则
    score = 0
    # 字体足够大加2分
    score += 2 if font_size >= TITLE_PROPERTIES["min_size"] else 0
    # 是粗体加1分
    score += 1 if is_bold else 0
    # 行数少于最大行加0.5分
    score += 0.5 if (text.count('\n') + 1) <= TITLE_PROPERTIES["max_lines"] else 0
    # 总长度不过长加0.5分
    score += 0.5 if len(text) <= TITLE_PROPERTIES["max_length"] else 0
    # 在图片之上加2分，否则减1分
    score += 2 if above else -1

    # 达到3分及以上则认定为标题
    return score >= 3
