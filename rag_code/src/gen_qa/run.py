# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   模块/变量定义部分
# ============================================================

# 导入操作系统相关模块
import os        # 操作系统相关的功能，如路径操作
# 导入正则表达式模块
import re        # 正则表达式，用于字符串匹配与查找
# 导入Python对象的序列化模块
import pickle    # Python对象的序列化与反序列化
# 导入时间处理模块
import time      # 时间相关操作，如延时与时间戳
# 导入随机数模块
import random    # 随机数生成
# 导入多线程模块
import threading # 多线程相关操作
# 导入JSON解析和生成模块
import json      # JSON 数据解析与生成
# 导入哈希算法模块
import hashlib   # 哈希算法，例如MD5、SHA

# 导入并发执行任务的工具
import concurrent.futures      # 并发执行任务的工具，如线程池和进程池
# 导入进度条库
from tqdm.auto import tqdm     # 进度条工具，用于显示处理进度
# 导入OpenAI官方API库
from openai import OpenAI      # OpenAI官方API库，用于与大语言模型交互
# 导入langchain文档对象
from langchain_core.documents import Document  # langchain库中的文档对象，便于处理文本数据

# 初始化随机数种子，保证实验复现性
random.seed(42)  # 设置随机数种子，保证实验结果可复现

# 定义文本最小切块大小
MINIMAL_CHUNK_SIZE = 100  # 文本最小切分块大小
# 定义最大线程并发数
MAX_WORKERS = 20  # 最大线程数/并发数
# 输入文档路径
INPUT_PATH = './data/processed_docs/clean_docs.pkl'  # 输入文档路径
# 问答对路径
QA_PATH = "./data/qa_pairs/qa_pair.json"  # 问答对数据路径
# 原始通用对话数据路径
CHATS_PATH = "./data/ut/raw_general_chats.txt"  # 原始通用对话数据路径
# 扩展QA输出路径
OUTPUT_PATH = "./data/qa_pairs/expand_qa_pair.json"  # 扩展后的问答对输出路径
# 训练集文件路径
TRAIN_PATH = "./data/qa_pairs/train_qa_pair.json"  # 训练集问答对路径
# 测试集文件路径
TEST_PATH = "./data/qa_pairs/test_qa_pair.json"  # 测试集问答对路径
# 测试集关键词问答对路径
TEST_KEYWORDS_PATH = "./data/qa_pairs/test_keywords_pair.json"  # 测试集关键词问答对路径

# ============================================================
#   Prompt模板定义
# ============================================================

# 上下文QA生成prompt模板
CONTEXT_PROMPT_TPL = """
我会给你一段文本（<document></document>之间的部分），你需要阅读这段文本，分别针对这段文本生成5个问题，和基于这段文本对问题的回答，回答请保持完整，无须重复问题。

对问题、答案的要求：
1.问题：问题要与这段文本相关，不要询问类似“这个问题的答案在哪一章”这样的问题;
2.答案：回答请保持完整且简洁，无须重复问题。答案要能够独立回答问题，而不是引用其他章节和页码，例如答案内容不能出现请参阅xx页码;
3.5个问题里面至少要包含一个需要综合*大段*文本才能回答的问题，但不要问类似“这一段主要讲了什么内容”这样的问题;

对输出的要求：
1.返回结果以JSON形式组织，格式为[{"question": "...", "answer": "..."}, ...]。
2.如果当前文本主要是目录，或者是一些人名、地址、电子邮箱等没有办法生成有意义的问题时，可以返回[]。

下方是文本：
<document>
{{document}}
</document>

请生成结果：
"""

# 问题多样化prompt模板
GENERALIZE_PROMPT_TPL = """
你是一个造句大师，请根据我输入的问题，生成具有意思相近的5个问题。

要求：
1.生成的问题要表达相近的意思，请探索采用不同的问法。
2.生成问题尽量口语化一点，可以不遵循原来的句式，例如：怎么打开车窗=》这个车的窗子要怎么才能开启
3.每一个问题用回车符连接，前面用序号开头，例如：1., 2., 3.

注意：不是回答问题，任务是输出5个同义句。

下方是输入的问题：
<question>
{{document}}
</question>

请生成结果：
"""

# 关键词抽取prompt模板
KEYWORDS_PROMPT_TPL = """
你是一名专业的汽车领域NLP工程师，任务是从给定的汽车行业文本中提取核心关键词。请按以下要求操作：

抽取原则：
1.优先提取汽车专业术语（如"涡轮增压"、"ADAS系统"）
2.保留产品型号/规格（如"MQB平台"、"2023款Model Y"）
3.包含技术特征（如"L2级自动驾驶"、"48V轻混"）
4.提取关键动作（如"召回"、"OTA升级"）


输出要求：
1.重点关注：动力总成/车身结构/汽车零部件/智能网联/辅助驾驶/新能源技术/充电设施/售后服务
2.过滤通用词汇（如"使用"、"包括"）
3.请输出最重要的关键词，关键词数量不得超过5个
4.如果没有关键词，请直接输出“无”


输出格式：
关键词列表，用逗号分隔
例如：行车记录仪,探测功能,辅助驾驶,车辆功率


下方是输入的问题：
<question>
{{document}}
</question>

请生成结果：

"""

# QA质量评测prompt模板
QA_QUALITY_PROMPT_TPL = """
你是一个汽车领域的专家，现在有人根据一份汽车用车手册，构造了一些问题，并对问题进行了回答。
你的任务是对这些问题（<question></question>之间的部分）和回答（<answer></answer>）进行打分。

结果请以JSON形式组织，格式如下（<result></result>之间的部分）：
<result>
{"score": ..., "reason": ...}
</result>
其中score是对问题-回答的打分，分值是一个int类型的值，取值范围为1-5。reason是打分的理由。

好的问题，应该是询问事实、观点等，不好的问题，通常要求做一些文本摘要等初级文字处理工作，类似于“这一段描述了什么”，“文本描述了什么”；或者询问的内容是图相关的，例如“图4展示了什么数据？”。
好的答案，应该能够回应问题，而不是回答无关的内容，不好的回答，会给出在原文中的引用，例如“第3章”等。

问题：
<question>
{{question}}
</question>

答案：
<answer>
{{answer}}
</answer>

请进返回JSON格式的数据即可，不要添加其他任何描述性信息。
"""

# ============================================================
#   LLM客户端设置
# ============================================================

# 初始化OpenAI LLM客户端对象
llm_client = OpenAI(
    api_key=os.environ['DOUBAO_API_KEY'],
    base_url=os.environ['DOUBAO_BASE_URL']
)

# ============================================================
#   构建PROMPT工具函数
# ============================================================

# 构建实际调用LLM API的PROMPT
def build_qa_prompt(prompt_tmpl, text):
    # 替换占位变量生成PROMPT文本
    prompt = prompt_tmpl.replace('{{document}}', text).strip()
    return prompt

# ============================================================
#   LLM API交互工具函数（包含重试）
# ============================================================

def chat(prompt, max_retry=3, debug=False, temperature=0.85, top_p=0.95):

    # 内部函数：发送一次请求
    def do_chat(prompt):
        completion = llm_client.chat.completions.create(
            model=os.environ["DOUBAO_MODEL_NAME"],
            messages=[
                {"role": "system", "content": "你是一个有用的人工智能助手."},
                {"role": "user", "content": prompt}
            ],
            top_p=top_p,
            temperature=temperature
        )
        return completion.choices[0].message.content

    # 先发起一次
    x = do_chat(prompt)
    # 若出错则重试（最多max_retry次）
    while max_retry > 0:
        try:
            return do_chat(prompt)
        except Exception as e:
            max_retry -= 1
            sleep_seconds = random.randint(1, 4)
            if debug:
                print(f"{str(e)}, remain retry: {max_retry}, sleeping {sleep_seconds}s {prompt}")
            time.sleep(sleep_seconds)
    # 如果全部失败返回None
    return None

# ============================================================
#   并发批量生成QA
# ============================================================

def gen_qa(splitted_docs, prompt_tmpl, qa_ckpt_filename, expand=False):
    # 初始化字典用于保存QA生成的结果
    qa_ckpt = {}
    # 线程锁，保证多线程安全写文件
    file_lock = threading.Lock()
    # 使用线程池进行并发调度
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # 如果是扩展模式，key是page_content
        if expand:
            print(f"expand: {expand}")
            futures = {doc.page_content: executor.submit(chat, build_qa_prompt(
                prompt_tmpl, doc.page_content), 3, True) for doc in splitted_docs if
                           doc.metadata['unique_id'] not in qa_ckpt}
        else:
            print(f"not expand: {expand}")
            # 否则，key是unique_id
            futures = {doc.metadata['unique_id']: executor.submit(chat, build_qa_prompt(
                prompt_tmpl, doc.page_content), 3, True) for doc in splitted_docs
                       if len(doc.page_content.replace('\n', '')) >= MINIMAL_CHUNK_SIZE and
                           doc.metadata['unique_id'] not in qa_ckpt}
        # 等待所有任务完成并收集结果
        for unique_id in tqdm(futures):
            future = futures[unique_id]
            result = future.result()
            if result is None:
                continue

            item = {'unique_id': unique_id, 'raw_resp': result}
            qa_ckpt[unique_id] = item

            # 使用线程锁保证写入文件安全
            # global file_lock
            file_lock.acquire()

            try:
                with open(qa_ckpt_filename, 'a') as f:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            except Exception as e:
                print(e)
            finally:
                file_lock.release()
    # 返回最终的字典
    return qa_ckpt


# ============================================================
#   主程序步骤
# ============================================================

if __name__ == "__main__":
    """
    
    # # ============================================================
    # #   载入已切分文档，对每个文档进行QA生成
    # # ============================================================  
    # # 加载经过切分与清洗的文档对象列表
    # splitted_docs = pickle.load(open(INPUT_PATH, "rb"))
    # # 打印待处理的文档块数量
    # print("待处理文件数：", len(splitted_docs))
    # # 打印第一个分块对象，便于检查数据结构
    # print(splitted_docs[0])
    # # 调用gen_qa函数为每个文档块生成问答对，CONTEXT_PROMPT_TPL为上下文QA提示词模板，QA_PATH为输出路径
    # qa_dict = gen_qa(splitted_docs, CONTEXT_PROMPT_TPL, QA_PATH) 

    # ============================================================
    #   读取基础问答对，抽取问题字段构建泛化问题输入列表
    # ============================================================  
    # 创建空列表用于存放待泛化（同义扩展）的问题Document对象
    question_docs = []
    # 打开已生成QA文件，逐行读取
    fd = open(QA_PATH, "r")
    # 初始化唯一编号计数器
    idx = 0
    # 逐行读取文件，每行对应一个分块的QA信息
    for line in fd:
        # 解析每一行从json字符串为字典
        info = json.loads(line)
        # 解析"raw_resp"字段获得问题与答案的列表（具体结构与模型输出有关）
        resp = json.loads(info["raw_resp"])
        # 遍历所有问题，炮制成待泛化Document对象
        for qa in resp:
            # 构造Document对象，唯一编号写入metadata
            question_docs.append(Document(page_content=qa["question"], metadata={"unique_id": str(idx)}))
            # 递增全局唯一编号
            idx += 1
    # 打印需要进行泛化扩写的问题总数
    print("待泛化问题数：", len(question_docs))

    # page_content='如何将个人手机设置为Model 3的手机钥匙？' metadata={'unique_id': '0'}
    # print(question_docs[0])

    # ============================================================
    #   对问题进行泛化生成（同义扩写），写入输出文件
    # ============================================================  
    # 调用gen_qa函数对所有问题执行同义表达扩写，expand=True表示按内容泛化，输出写入OUTPUT_PATH
    expand_qa_dict = gen_qa(question_docs, GENERALIZE_PROMPT_TPL, OUTPUT_PATH, expand=True) 

    """

    
    # ============================================================
    #   1. 读取原始问答对和扩展问答对（同义问题）
    # ============================================================
    print("读取原始问答对和扩展问答对（同义问题）")
    # 定义一个空字典用于存储原始问答对
    qa_dict = {}
    # 打开原始QA json文件
    with open(QA_PATH) as fd:
        # 逐行读取文件
        for line in fd:
            # 将每行json字符串解析为字典
            info = json.loads(line)
            # 以unique_id为键存储问答信息
            qa_dict[info["unique_id"]] = info
    # 定义一个空字典用于存储扩展问答对
    expand_qa_dict = {}
    # 打开扩展问答输出文件
    with open(OUTPUT_PATH) as fd:
        # 逐行读取文件
        for line in fd:
            # 将每行json字符串解析为字典
            info = json.loads(line)
            # 以unique_id为键存储扩展问答信息
            expand_qa_dict[info["unique_id"]] = info

    # ============================================================
    #   2. 处理扩展问答映射 - 为每个question收集所有同义表达
    # ============================================================
    print("处理扩展问答映射 - 为每个question收集所有同义表达")
    # 建立用于存储同义问题的字典
    expand_qa_pairs = {}
    # 遍历扩展问答字典
    for unique_id, info in expand_qa_dict.items():
        # 取出unique_id（即原始question）
        question = info["unique_id"]
        # 取出扩展后的多句同义问题
        expand_questions = info["raw_resp"]
        # 按换行符分割为多行
        expand_questions = expand_questions.split("\n")
        # 去除每一行的编号和前后空格
        expand_questions = [re.sub(r'^\d[.. ]', '', item).strip() for item in expand_questions]
        # 写入同义表达映射表
        expand_qa_pairs[question] = expand_questions

    # ============================================================
    #   3. 组建训练集、测试集正文部分（多表达+数据清洗+切分）
    # ============================================================
    print("组建训练集、测试集正文部分（多表达+数据清洗+切分）")
    # 初始化训练集和测试集列表
    train_qa_pairs = []
    test_qa_pairs = []
    # 遍历原始QA字典（每个unique_id为一段chunk的问答集合）
    for unique_id, info in qa_dict.items():
        # 解析原始回复为json
        resp = json.loads(info["raw_resp"])
        # 遍历每组QA
        for qa in resp:
            # 提取问题文本并去除空格
            question = qa["question"].strip()
            # 提取答案文本并去除空格
            answer = qa["answer"].strip()
            # 去除“不准确/未提及”的答复（数据清洗）
            if "无法准确" in answer or "未提及" in answer:
                continue
            # 合并原始问题和扩展问题同义表达
            expand_questions = [question] + expand_qa_pairs[question] 
            # 遍历所有问法表达
            for query in expand_questions:
                # 计算hash保证唯一
                unique_id = hashlib.md5(query.encode('utf-8')).hexdigest()
                # 封装成数据项
                item = {
                    "unique_id": unique_id,
                    "question": query,
                    "answer": answer 
                }
                # 9:1比例切分训练/测试集
                if random.random() < 0.9:
                    train_qa_pairs.append(item)
                else:
                    test_qa_pairs.append(item)

    # ============================================================
    #   4. 打印数据量信息
    # ============================================================
    print("打印数据量信息")
    # 打印训练集和测试集的样本数
    print("训练集QA数：", len(train_qa_pairs), "测试集QA数：", len(test_qa_pairs))

    # ============================================================
    #   5. 构建测试答案“关键词提取”用的文档对象
    # ============================================================
    print("构建测试答案“关键词提取”用的文档对象")
    # 构造测试集唯一答案文档对象
    test_answer_docs = []
    # 取出所有测试集唯一答案去重后的集合
    unique_test_answers = set([item["answer"] for item in test_qa_pairs])
    # 遍历唯一答案列表，构建Document对象
    for idx, answer in enumerate(unique_test_answers):
        test_answer_docs.append(Document(page_content=answer, metadata={"unique_id": str(idx)}))

    # ============================================================
    #   6. 用LLM对答案进行关键词抽取（只在test集做）
    # ============================================================
    print("用LLM对答案进行关键词抽取（只在test集做）")
    # 输出抽取关键词的文档数量
    print("待抽取关键词docs数：", len(test_answer_docs))
    # LLM抽取关键词
    keywords_dict = gen_qa(test_answer_docs, KEYWORDS_PROMPT_TPL, TEST_KEYWORDS_PATH, expand=True) 

    # ============================================================
    #   7. 映射test答案到其对应的关键词
    # ============================================================
    print("映射test答案到其对应的关键词")
    # 构建测试答案关键词的映射
    keywords_mapping = {}
    # 遍历关键词抽取结果
    for unique_id, info in keywords_dict.items():
        # 拆分关键词字符串
        keywords = info["raw_resp"].split(",")
        # 去除无效关键词
        kewyords = [item for item in keywords if item not in ["无", "Model 3"]]
        # 写入映射字典
        keywords_mapping[info["unique_id"]] = kewyords 

    # ============================================================
    #   8. 给测试集样本添加keywords字段
    # ============================================================
    print("给测试集样本添加keywords字段")
    for info in test_qa_pairs:
        # 取出该答案对应关键词
        keywords = keywords_mapping[info["answer"]]
        # 赋值到QA项
        info["keywords"] = keywords

    # ============================================================
    #   9. 负样本处理、扩充训练集与测试集
    # ============================================================
    print("负样本处理、扩充训练集与测试集")
    # 负样本部分：读取原始对话文本
    chats_data = open(CHATS_PATH).readlines()
    # 去除每行首尾空白字符
    chats_data = [item.strip() for item in chats_data]

    # 设定随机种子让样本分布可复现
    random.seed(42)
    # 按概率将负样本分别放入训练和测试集
    for line in chats_data:
        if random.random() < 0.95:
            train_qa_pairs.append({
                "unique_id": hashlib.md5(line.encode('utf-8')).hexdigest(),
                "question": line, 
                "answer": "无答案"
            })

        else:
            test_qa_pairs.append({
                "unique_id": hashlib.md5(line.encode('utf-8')).hexdigest(),
                "question": line, 
                "answer": "无答案",
                "keywords": []

            })

    # ============================================================
    #   10. 保存最终训练集和测试集
    # ============================================================
    print("保存最终训练集和测试集")
    # 再次设置随机种子确保数据顺序一致
    random.seed(42)
    # 写入训练集
    with open(TRAIN_PATH, "w") as fd:
        random.shuffle(train_qa_pairs)
        fd.write(json.dumps(train_qa_pairs, ensure_ascii=False, indent=2))
        print("训练集已写入:", TRAIN_PATH, len(train_qa_pairs))

    # 再次设置随机种子确保数据顺序一致
    random.seed(42)
    # 写入测试集
    with open(TEST_PATH, "w") as fd:
        random.shuffle(test_qa_pairs)
        fd.write(json.dumps(test_qa_pairs, ensure_ascii=False, indent=2))
        print("测试集已写入:", TEST_PATH, len(test_qa_pairs))
