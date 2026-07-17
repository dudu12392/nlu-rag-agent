# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   Python标准库和相关依赖模块的导入
# ============================================================  

# 导入gc模块用于垃圾回收
import gc
# 导入math模块用于数学计算
import math
# 导入json模块用于数据序列化和反序列化
import json
# 导入logging模块用于日志处理
import logging
# 导入torch库，主要用于深度学习相关操作
import torch
# 导入defaultdict用于提供带默认值的字典
from collections import defaultdict
# 导入nullcontext作为上下文管理器
from contextlib import nullcontext
# 导入dataclass和field用于数据类定义
from dataclasses import dataclass, field
# 导入Path用于路径处理
from pathlib import Path
# 导入tqdm用于进度条显示
from tqdm import tqdm
# 导入Union等类型注解
from typing import Union, List, Tuple, Any
# 导入numpy用于数值计算
import numpy as np
# 导入Tensor和nn用于张量计算和神经网络定义
from torch import Tensor, nn
# 导入函数式API
import torch.nn.functional as F
# 导入langchain_core中的Document类作为文档对象
from langchain_core.documents import Document
# 导入ManagerWatchdog用于worker管理
from torch.utils.data._utils.worker import ManagerWatchdog
# 再次导入tqdm用于进度显示（已在上方导入，重复无影响）
from tqdm import tqdm
# 导入transformers相关tokenizer和模型等
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoModel, is_torch_npu_available
# 导入vllm中的LLM类和SamplingParams参数类
from vllm import LLM, SamplingParams
# 导入vllm分布式中销毁模型并行的方法
from vllm.distributed.parallel_state import destroy_model_parallel
# 导入CrossEncoder与SentenceTransformer (句子编码与跨编码)
from sentence_transformers import CrossEncoder, SentenceTransformer
# 导入vllm输入的数据结构
from vllm.inputs.data import TokensPrompt

# ============================================================
#   Qwen3重排序器vLLM实现类定义
# ============================================================  

class Qwen3ReRankervLLM(CrossEncoder):
    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  初始化方法，加载模型、分词器，设置参数                 */
    # /*└─────────────────────────────────────────────────────────┘*/
    def __init__(self, model_path, instruction="Given the user query, retrieval the relevant passages", **kwargs):
        # 获取可用GPU数量设置模型并行
        number_of_gpu=torch.cuda.device_count()
        # 保存全局指令
        self.instruction = instruction
        # 加载指定路径的分词器
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        # 设置分词器的padding方向为左侧
        self.tokenizer.padding_side = "left"
        # 设置pad_token为eos_token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        # 构建prompt后缀（vllm格式输出识别）
        self.suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        # 获取最大长度参数，默认为8192
        self.max_length=kwargs.get('max_length', 8192)
        # 对后缀字符串进行分词得到token列表
        self.suffix_tokens = self.tokenizer.encode(self.suffix, add_special_tokens=False)
        # 获取"yes"的token id
        self.true_token = self.tokenizer("yes", add_special_tokens=False).input_ids[0]
        # 获取"no"的token id
        self.false_token = self.tokenizer("no", add_special_tokens=False).input_ids[0]
        # 定义采样参数，控制解码行为
        self.sampling_params = SamplingParams(temperature=0, 
            top_p=0.95, 
            max_tokens=1,
            logprobs=20, 
            allowed_token_ids=[self.true_token,self.false_token],
        )
        # 初始化LLM推理引擎，指定多卡并行等配置
        self.lm = LLM(
            model=model_path,
            tensor_parallel_size=number_of_gpu,
            max_model_len=10000,
            enable_prefix_caching=True,
            distributed_executor_backend='ray',
            gpu_memory_utilization=0.8,
            enforce_eager=True,   # 关闭 torch.compile，避免 "failed to get the hash of the compiled graph"
        )

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│ 格式化组装重排序模型输入，拼接系统消息与用户内容        */
    # /*└─────────────────────────────────────────────────────────┘*/
    def format_instruction(self, instruction, query, doc):
        # 判断query是否为元组，若是则重新赋值指令与查询
        if isinstance(query, tuple):
            instruction = query[0]
            query = query[1]
        # 构建多轮消息格式数据
        text = [
            {"role": "system", "content": "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."},
            {"role": "user", "content": f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"}
        ]
        # 返回格式化后的消息结构
        return text

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│ 对候选文档batch进行重排序打分，并返回topk排序结果       */
    # /*└─────────────────────────────────────────────────────────┘*/
    def rank(self, query, candidate_docs, topk=10):
        # 构造批查询列表，每个文档配一个query
        queries = [query] * len(candidate_docs)
        # 对每一条候选文档构建带指令的输入消息列表
        messages = [self.format_instruction(self.instruction, query, doc.page_content) for query, doc in zip(queries, candidate_docs)]
        # 将消息应用vllm的chat模板转换为token（返回list[list[int]]）
        messages =  self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
        )
        # 裁剪并拼接suffix，保证长度不超过设定限制
        messages = [ele[:self.max_length] + self.suffix_tokens for ele in messages]
        # 转为TokensPrompt便于vllm推理
        messages = [TokensPrompt(prompt_token_ids=ele) for ele in messages]
        # 进行vllm模型推理获取输出
        outputs = self.lm.generate(messages, self.sampling_params, use_tqdm=False)
        # 初始化文档置信分列表
        scores = []
        # 遍历每一条文档输出计算概率分数
        for i in range(len(outputs)):
            # 获取本轮输出最后token的logprobs
            final_logits = outputs[i].outputs[0].logprobs[-1]
            # 获取生成token数量（后续如需统计可用）
            token_count = len(outputs[i].outputs[0].token_ids)
            # 如果未命中true_token则默认logit超小
            if self.true_token not in final_logits:
                true_logit = -10
            else:
                true_logit = final_logits[self.true_token].logprob
            # 如果未命中false_token也给默认-10
            if self.false_token not in final_logits:
                false_logit = -10
            else:
                false_logit = final_logits[self.false_token].logprob
            # 将log概率转为正概率
            true_score = math.exp(true_logit)
            false_score = math.exp(false_logit)
            # softmax归一化为最终yes得分
            score = true_score / (true_score + false_score)
            # 保存score到分数列表
            scores.append(score)
        # 根据得分进行排序并选topk输出文档
        response = [
            doc
            for score, doc in sorted(
                zip(scores, candidate_docs), reverse=True, key=lambda x: x[0]
            )
            ][:topk]
        # 返回topk排序后文档
        return response

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│ 释放模型分布式资源，销毁模型进程池                    */
    # /*└─────────────────────────────────────────────────────────┘*/
    def stop(self):
        destroy_model_parallel()

# ============================================================
#   重排序模型功能测试样例
# ============================================================  
if __name__ == '__main__':
    # 指定qwen3重排序本地权重路径
    qwen3_reranker = "./models/Qwen3-Reranker-4B"
    # 实例化重排序模型对象
    bge_rerank = Qwen3ReRankervLLM(qwen3_reranker)
    # 构造示例query
    query = "今天天气怎么样"
    # 构造示例待排序文档（字符串列表方式）
    docs = ["你好", "今天天气不错", "今天有雨吗"]
    # 转换为Document对象，添加最小metadata
    docs = [Document(page_content=doc, metadata={}) for doc in docs]
    # 调用重排序模型进行rank操作
    response = bge_rerank.rank(query, docs)
    # 打印最终排序结果
    print(response)
