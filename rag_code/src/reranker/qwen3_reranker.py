# -*- coding: utf-8 -*-
# --------------------------------------------
# --------------------------------------------

# ============================================================
#   Python标准库与相关依赖导入
# ============================================================  
# 导入warnings用于忽略不必要的警告
import warnings
# 导入torch用于深度学习推理
import torch
# 从transformers中导入AutoModel, AutoTokenizer, AutoModelForCausalLM用于模型加载与推理
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
# 导入Document类用于文档结构
from langchain_core.documents import Document
# 忽略全部警告信息
warnings.filterwarnings("ignore")

# ============================================================
#   Qwen3重排序主类定义
# ============================================================  
class Qwen3ReRanker(object):
    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  初始化方法，加载模型与分词器，设置核心参数             */
    # /*└─────────────────────────────────────────────────────────┘*/
    def __init__(self, model_path, max_length=4096):
        # 加载 rerank 模型

        # 加载分词器，padding方向设置为左侧
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
        # 加载重排序因果语言模型，使用GPU并设为推理模式
        self.model = AutoModelForCausalLM.from_pretrained(model_path).cuda().eval()

        # 获取"no"的token id
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        # 获取"yes"的token id
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        # 设置最大token长度
        self.max_length = max_length 

        # 定义prompt的system前缀
        prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
        # 定义prompt的assistant后缀
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        # 对前缀进行分词编码
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        # 对后缀进行分词编码
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)
        # 设置检索任务说明
        self.task = 'Given a web search query, retrieve relevant passages that answer the query'

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  拼接格式化输入任务指令                                 */
    # /*└─────────────────────────────────────────────────────────┘*/
    def format_instruction(self, instruction, query, doc):
        # 如果没有用户指定指令，则用默认任务描述
        if instruction is None:
            instruction = 'Given a web search query, retrieve relevant passages that answer the query'
        # 拼接prompt输入字符串
        output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(instruction=instruction,query=query, doc=doc)
        return output

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  对变长输入文本进行分词与拼装成最终模型输入              */
    # /*└─────────────────────────────────────────────────────────┘*/
    def process_inputs(self, pairs):
        # 对输入对(batch)进行tokenize, 长度做处理，去除特殊token
        inputs = self.tokenizer(
            pairs, padding=False, truncation='longest_first',
            return_attention_mask=False, max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens)
        )
        # 每条输入拼接前后缀prompt
        for i, ele in enumerate(inputs['input_ids']):
            inputs['input_ids'][i] = self.prefix_tokens + ele + self.suffix_tokens
        # 批量对齐pad变为tensor
        inputs = self.tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=self.max_length)
        # 所有模型输入移至正确device
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        return inputs

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│  模型输出logits分数，获得“Yes”和“No”概率                */
    # /*└─────────────────────────────────────────────────────────┘*/
    @torch.no_grad()
    def compute_logits(self, inputs, **kwargs):
        # 前向推理得到末位logits分数
        batch_scores = self.model(**inputs).logits[:, -1, :]
        # 获取“Yes”分数向量
        true_vector = batch_scores[:, self.token_true_id]
        # 获取“No”分数向量
        false_vector = batch_scores[:, self.token_false_id]
        # 拼成[no,yes]分数
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        # 映射为log-softmax概率空间
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        # 取“Yes”概率作为最终得分
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    # /*┌─────────────────────────────────────────────────────────┐*/
    # /*│ 主重排序接口，输入query和候选文档，输出前k相关文档      */
    # /*└─────────────────────────────────────────────────────────┘*/
    def rank(self, query, candidate_docs, topk=10):
        # 输入文档对，返回每一对(query, doc)的相关得分，并从大到小排序
        """
        queries = [query] * len(candidate_docs)
        documents = [doc.page_content for doc in candidate_docs]

        # 如果显存不足, 可以改为单条预测
        """
        # 初始化分数列表
        scores = []
        # 遍历所有候选文档，单条构建输入
        for docc in candidate_docs:
            # 将当前文档page_content取出
            documents = [docc.page_content]
            # 构造query列表
            queries = [query]
            # 构建指令与文档对
            pairs = [self.format_instruction(self.task, query, doc) for query, doc in zip(queries, documents)]
            # 分词与拼装batch输入
            inputs = self.process_inputs(pairs)
            # 获取单条预测分数(Yes概率)
            score = self.compute_logits(inputs)
            # 添加到分数序列
            scores.append(score)

        # （注：下面block batch处理代码在此逻辑无实际作用）
        pairs = [self.format_instruction(self.task, query, doc) for query, doc in zip(queries, documents)]
        # 再次tokenize（已覆盖于上）,便于后续修改为batch预测
        inputs = self.process_inputs(pairs)
        scores = self.compute_logits(inputs)

        # 按分数（从大到小）排序，返回TopK文档
        response = [
            doc
            for score, doc in sorted(
                zip(scores, candidate_docs), reverse=True, key=lambda x: x[0]
            )
            ][:topk]
        return response

# ============================================================
#   主调试脚本，示例用法
# ============================================================  
if __name__ == "__main__":
    # 指定qwen3 rerank权重模型路径
    qwen3_reranker = "./models/Qwen3-Reranker-4B"
    # 实例化重排序器
    bge_rerank = Qwen3ReRanker(qwen3_reranker)
    # 输入查询语句
    query = "今天天气怎么样"
    # 输入可选待重排序文档
    docs = ["你好", "今天天气不错", "今天有雨吗"]
    # 包装为Document对象
    docs = [Document(page_content=doc, metadata={}) for doc in docs]
    # 调用rank获取重排序后的结果
    response = bge_rerank.rank(query, docs)
    # 打印输出相关文档
    print(response)
