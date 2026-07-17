# 智能座舱 AI Agent 系统 — 终极项目解析手册

> —— 每个文件逐一解读，一行代码都不放过 ——

---

## 目录

- [第一章 项目总体定位与关系](#第一章-项目总体定位与关系)
- [第二章 NLU Agent — 每一个文件做什么](#第二章-nlu-agent--每一个文件做什么)
  - [2.1 入口文件](#21-入口文件)
  - [2.2 配置层](#22-配置层)
  - [2.3 客户端层 client](#23-客户端层-client)
  - [2.4 Function Call 核心层](#24-function-call-核心层)
  - [2.5 对话管理层 dm](#25-对话管理层-dm)
  - [2.6 训练层 train](#26-训练层-train)
  - [2.7 MCP 协议层 mcp_core](#27-mcp-协议层-mcp_core)
  - [2.8 工具层 utils](#28-工具层-utils)
  - [2.9 测试与评估层](#29-测试与评估层)
  - [2.10 预训练权重与数据](#210-预训练权重与数据)
- [第三章 RAG Code — 每一个文件做什么](#第三章-rag-code--每一个文件做什么)
  - [3.1 主入口脚本](#31-主入口脚本)
  - [3.2 全局常量](#32-全局常量)
  - [3.3 解析层 parser](#33-解析层-parser)
  - [3.4 检索器层 retriever](#34-检索器层-retriever)
  - [3.5 精排层 reranker](#35-精排层-reranker)
  - [3.6 客户端层 client](#36-客户端层-client)
  - [3.7 服务端 server](#37-服务端-server)
  - [3.8 数据模型层 fields](#38-数据模型层-fields)
  - [3.9 问答对生成 gen_qa](#39-问答对生成-gen_qa)
  - [3.10 工具函数 utils](#310-工具函数-utils)
  - [3.11 LLaMA-Factory 微调框架](#311-llama-factory-微调框架)
- [第四章 面试高频问答（20题）](#第四章-面试高频问答20题)
- [第五章 两套独立场景包装方案](#第五章-两套独立场景包装方案)
- [第六章 部署手册](#第六章-部署手册)

---

## 第一章 项目总体定位与关系


### 1.1 项目一：NLU Agent（任务型对话 Agent）

**核心定位**：车载语音助手的"意图理解与动作执行引擎"。

**一句话概括**：用户说一句话 → 系统理解意图 → 匹配200+种操作函数 → 控制车辆设备。

**适用场景**：驾驶员/乘客在开车途中，通过语音控制空调、车窗、导航、音乐、电话等。

**核心挑战**：毫秒级响应、多轮对话连贯性、200+意图精确匹配、高并发长连接。

### 1.2 项目二：RAG Code（检索增强生成问答系统）

**核心定位**：汽车用户手册的"智能检索与问答引擎"。

**一句话概括**：用户提问 → 从PDF手册中检索相关段落 → 精排 → LLM生成带溯源的答案。

**适用场景**：车主遇到问题查阅用户手册（手机App、网页、客服系统），非实时场景。

**核心挑战**：PDF解析质量、检索召回精度、答案幻觉控制、文档切分粒度平衡。

### 1.3 为什么要分成两个项目

- **NLU Agent** → "怎么做"（控制类指令），需要快速执行动作，延迟敏感
- **RAG Code** → "是什么/为什么"（知识类问答），需要深度理解，延迟容忍度高

---

## 第二章 NLU Agent — 每一个文件做什么

### 2.1 入口文件

#### start.py — 主服务（最重要，约160行）

- **框架**：Flask + Flask-SocketIO，端口 8080
- **核心职责**：
  1. 创建 Flask 应用 + SocketIO（WebSocket长连接），支持CORS跨域
  2. `/health` 端点：健康检查
  3. Socket.IO 事件监听：`connect` / `disconnect` / `request_nlu`
  4. **`request_nlu` 事件处理器（最核心方法）**：
     - 用 `ThreadPoolExecutor(max_workers=10)` 同时启动5个线程：
       - 线程1：`request_rewrite`（query改写）
       - 线程2：`request_arbitration`（仲裁A/B/C/D分类）
       - 线程3：`request_nlu`（NLU语义理解）
       - 线程4：`request_reject`（拒识判断）
       - 线程5：`request_correlation`（多轮相关性）
     - 根据仲裁结果路由：**A类(task)**→等待NLU结果，**C类(chat)**→百科闲聊兜底
  5. **流式推送**：状态码 `0`=开始帧, `1`=中间帧(逐token), `2`=结束帧, `-1`=拒识
  6. **Redis 会话存储**：`voice:last_service:{sender_id}`，TTL=40秒

#### dialog.py — 客户端测试脚本（约60行）

- 用 `python-socketio` 客户端连接主服务，模拟车载终端交互

#### test.py — 独立测试脚本（约30行）

- 调用 NLU 微服务（`chatnlu_infer.py`）进行单条文本测试

#### server.sh — 一键启动脚本

启动顺序：
1. Redis Server
2. `reject_infer.py`（Port 8007）
3. `intent_infer.py`（Port 8008）
4. `chatnlu_infer.py`（Port 8009）
5. `start.py`（Port 8080）

#### e2e_score.py — 端到端准确率评估（约30行）

统计500条多轮对话case的准确率。

---

### 2.2 配置层

#### config/config.ini

| 变量 | 说明 |
|------|------|
| `API_KEY` | 豆包API密钥 |
| `BASE_URL` | LLM Chat Completion 接口 |
| `BOT_URL` | 豆包Bot API |
| `AMAP_MAPS_API_KEY` | 高德地图API密钥 |
| `REJECT_URL` | 拒识微服务 (Port 8007) |
| `INTENT_URL` | 意图识别微服务 (Port 8008) |
| `NLU_URL` | NLU理解微服务 (Port 8009) |
| `ENTRY_URL` | 主服务入口 (Port 8080) |

#### config/class.txt

意图分类标签映射：`ID:中文名称:函数英文名`（如 `1:打开播放器:Open_Player`）

#### config/slot_intent.json

200+ Function 槽位Schema定义

---

### 2.3 客户端层 client

#### client/arbitration.py — 仲裁模块（约70行）

**功能**：判断用户输入属于 A/B/C/D 哪一类

技术实现：
1. 从Redis读历史(最近6轮)
2. 调用豆包LLM，流式请求，只取第一个token
3. 返回值：`task(A)` / `faq(B)` / `chat(C/D)`
4. 使用 `ARBITRAION_SYSTEM_PROMPT`（1500字超长Prompt）

#### client/rewrite.py — Query改写模块（约60行）

**功能**：指代消解、语义补全、谓宾结构完善

核心规则：
- 指代词替换（"他"→"李荣浩"）
- 谓宾补全（"带我去"→"带我去电影院"）
- 防误改：改写结果与原始query字符重叠度必须≥1/4
- 歌名/地名同名时根据谓语动词判断

#### client/nlu.py — NLU微服务调用客户端（约40行）

向 Port 8009 发 HTTP POST 获取NLU结果

#### client/reject.py — 拒识判断客户端（约40行）

调用 BERT Tiny 微服务（Port 8007），返回 0(拒识)/1(可答)

#### client/correlation.py — 多轮相关性判断（约50行）

快速规则：query完全相同→直接"是"；上一轮已拒识→直接"否"

#### client/nlg.py — 自然语言生成（约40行）

将工具返回的结构化数据→小清新风格友好回复

#### client/stream_chat.py — 百科闲聊模块（约100行）

流式处理：遇到中文标点或每5个字符 yield 一段

---

### 2.4 Function Call 核心层

#### function_call/chatnlu_infer.py — NLU微服务核心（约130行，FastAPI + Port 8009）

**两阶段策略**：

Step 1 - BERT粗排：POST到意图识别微服务，获取Top5候选函数
Step 2 - LLM精排：将Top5 Function Schema作为tools传给LLM做最终选择+槽位提取
Step 3 - 如果 enable_dm=True → DMFactory 获取工具返回+NLG

#### function_call/function.py — Function Schema定义（约6825行）

200+个车载操作函数的OpenAI Function Call格式Schema，覆盖：

| 领域 | 数量 | 示例 |
|------|------|------|
| MEDIA | 40+ | `Open_Player`, `Search_Music`, `Media_Next` |
| AUTO/AC | 60+ | `Open_Air_Condition`, `Open_Window` |
| NAVI | 40+ | `Go_POI`, `Open_Nav`, `Avoid_Congestion` |
| PHONE | 10+ | `Call_Phone_By_Contact` |
| WEATHER | 20+ | `Query_Weather`, `Ask_Clothes` |
| SYSTEM | 30+ | `Set_Wakeup_Words`, `Dec_Sound_Volume` |

#### function_call/slot_process.py — 槽位后处理（约80行）

- `value_process()`：位置映射（主驾→MAIN）、百分数转小数、极端值统一
- `intent_slot()`：提取function.name+arguments，通过slot_map映射标准槽位名

---

### 2.5 对话管理层 dm

#### dm/factory.py — DM工厂（约20行）

根据名称(weather/music/maps)分发到对应DM处理器

#### dm/weather.py — 天气对话管理（约40行）

使用 `sinan` 库解析中文日期，通过 MCPClient 调用高德 `maps_weather`

#### dm/music.py — 音乐对话管理（约30行）

调用 `music_server.py` 的 `search_music()` 函数

#### dm/maps.py — 地图对话管理（约35行）

通过 MCPClient 调用高德 `maps_text_search`

---

### 2.6 训练层 train

#### train/run.py — 训练入口（约40行）

```bash
python run.py --model bert --data intent
python run.py --model bert_tiny --data reject
```

#### train/train_eval.py — 训练评估逻辑（约100行）

- **BertAdam优化器**：带warmup的AdamW变体
- **Early Stopping**：超过1000个batch验证loss不降则停止

#### train/data_helper.py — 数据加载器（约90行）

- 数据格式：`text\tlabel`
- BERT tokenizer → `[CLS] + tokens` → padding到32

#### train/intent_infer.py — 意图识别推理服务（FastAPI + Port 8008）

BERT base 模型推理 → Softmax → Top5 → `{data: "id1,id2,...", score: "s1,s2,..."}`

#### train/reject_infer.py — 拒识推理服务（FastAPI + Port 8007）

BERT Tiny 二分类 → 概率>0.5→1(可答)，否则0(拒识)

#### train/models/bert.py — BERT base（约40行）

Config：pad_size=32, batch_size=128, lr=5e-5, hidden_size=768
Model：BERT Encoder → [CLS] → Linear(768, num_classes)

#### train/models/bert_tiny.py — BERT Tiny（约40行）

hidden_size=312（约1/2.5的base）

#### train/core/ — BERT核心组件库

- **modeling.py（1200行）**：完整BERT实现（Embeddings/SelfAttention/Encoder/Pooler）
- **tokenization.py（400行）**：BasicTokenizer + WordpieceTokenizer
- **optimization.py（170行）**：BertAdam（warmup + 线性衰减）
- **file_utils.py（250行）**：模型文件加载/缓存

---

### 2.7 MCP 协议层 mcp_core

#### mcp_core/mcp_client.py — MCP通用客户端（约80行）

基于Anthropic MCP协议，支持 `.py` 和 `.js` Server

#### mcp_core/amp_server.py — 高德地图MCP服务器（约350行）

13个工具：地图编码/逆编码/IP定位/天气/骑行/步行/驾车/公交/距离/POI搜索/周边搜索

#### mcp_core/music_server.py — QQ音乐MCP服务器（约50行）

`search_music(keyword, page, num)` → 歌曲列表

---

### 2.8 工具层 utils

#### utils/redis_tool.py — Redis客户端（约55行）

单例连接池，容错装饰器，`set(key, value, ex)` + `get(key)`

#### utils/logger.py — 日志工具（约80行）

单例Session + trace_id追踪，支持 LOG_LEVEL 环境变量

---

### 2.9 测试与评估层

| 文件 | 功能 |
|------|------|
| `test/intent_benchmark.py` | 意图分类基准测试 |
| `test/nlu_benchmark.py` | NLU端到端基准测试 |
| `test/reject_benchmark.py` | 拒识基准测试 |
| `test/data/` | 测试数据集（单轮/多轮） |
| `test/result/` | 测试结果输出 |

---

### 2.10 预训练权重与数据

- `train/pretrained/chinese_roberta_wwm_ext/` — RoBERTa中文全词掩码版
- `train/pretrained/roberta_tiny_clue/` — RoBERTa Tiny版
- `train/saved/intent/bert.ckpt` — 训练完成的意图分类检查点
- `train/saved/reject/bert_tiny.ckpt` — 训练完成的拒识分类检查点

---

## 第三章 RAG Code — 每一个文件做什么

### 3.1 主入口脚本

#### build_index.py — 索引构建脚本（约80行）

| 步骤 | 操作 | 产出 |
|------|------|------|
| Step 1 | 解析PDF：`load_pdf()` | `raw_docs.pkl` |
| Step 2 | LLM清洗：`request_llm_clean(raw_docs)` | `clean_docs.pkl` |
| Step 3 | 文档切分：`texts_split(clean_docs)` | `split_docs.pkl` + MongoDB |
| Step 4 | 索引入库：`BM25(docs)` + `MilvusRetriever(docs)` | 索引文件 |

幂等设计：每步检查pkl是否存在，存在则跳过。

#### infer.py — 交互式推理脚本（约80行）

```
BM25召回(10) → Milvus BGE-M3召回(10) →
merge_docs去重 → BGE-M3 Cross-Encoder精排(5) →
Context拼接 → LLM生成 → post_processing
```

#### generate_sft_data.py — SFT数据生成（约200行）

1. 读取问答对 → 检索+精排 → LLM生成答案
2. 提取引用编号 → 构建正例/负例
3. 输出Summary数据(`{instruction, input, output}`) + Rerank数据(`{query, content, label}`)

#### final_score.py — 评估脚本（约160行）

| 指标 | 方法 |
|------|------|
| 关键词命中率 | Jaccard系数 |
| 语义相似度 | text2vec余弦相似度 |
| 加权得分 | `0.2*关键词分 + 0.8*语义分` |
| RAGAS ContextRecall | LLM评估上下文覆盖度 |
| RAGAS ContextPrecision | LLM评估上下文精确度 |

---

### 3.2 全局常量

#### src/constant.py（约30行）

```python
base_dir = "/root/autodl-tmp/RAG/"
pdf_path = base_dir + "data/Tesla_Manual.pdf"
bge_m3_model_path = base_dir + "models/BAAI/bge-m3"
milvus_db_path = base_dir + "data/saved_index/milvus.db"
# ...30+路径常量
```

---

### 3.3 解析层 parser

#### parser/pdf_parse.py — PDF解析与文档切分（约200行）

**函数1 `load_pdf()`**：PyMuPDF(fitz)逐页解析，过滤目录页，提取文本+图片

**函数2 `texts_split(raw_docs)`** — ★ 双层文档切分（核心创新）：

```
外层循环：每个raw_doc
  a) request_semantic_chunk() ← 语义切分微服务聚类分组
  b) 语义组→父文档(parent_doc, <512字符)，存MongoDB
  c) RecursiveCharacterTextSplitter(chunk_size=256, overlap=50)→子文档
  d) 子文档通过parent_id关联父文档，也存MongoDB
返回所有子文档列表
```

**设计优势**：子文档检索（精度高）→升维到父文档（语义完整）

**函数3 `save_2_mongo(split_docs)`**：`update_one({unique_id}, {$set: ...}, upsert=True)`

#### parser/image_handler.py — 图片处理（约130行）

**标题识别启发式评分算法**：

| 条件 | 得分 |
|------|------|
| 字体大小 ≥ 10 | +2 |
| 是粗体 | +1 |
| 行数 ≤ 3 | +0.5 |
| 长度 ≤ 30 | +0.5 |
| 在图片之上 | +2 |
| 不在图片之上 | -1 |

总分 ≥ 3 → 认定为标题

---

### 3.4 检索器层 retriever

#### retriever/retriever.py — 检索器基类（约15行）

`BaseRetriever(ABC)` → 要求子类实现 `retrieve_topk(query, topk)`

#### retriever/bm25_retriever.py — BM25关键词检索器（约90行）

- jieba分词 + 停用词过滤
- `tokenize()` → `BM25Retriever.from_documents(docs, preprocess_func=tokenize)`
- pickle持久化，支持热加载

#### retriever/milvus_retriever.py — Milvus+BGE-M3向量检索器（约150行）

BGE-M3同时生成dense(1024维)+sparse(词权重)两种向量：

```
hybrid_search()★核心方法：
  AnnSearchRequest(dense) + AnnSearchRequest(sparse)
  → RRFRanker()融合（无需手动调权）
  → self.col.hybrid_search([sparse_req, dense_req], rerank=RRFRanker())

retrieve_topk()外部入口：
  encode_queries() → hybrid_search() → 关联MongoDB补全metadata
```

---

### 3.5 精排层 reranker

#### reranker/bge_m3_reranker.py — BGE-M3 Cross-Encoder（约50行）

- HuggingFace加载 `AutoModelForSequenceClassification`
- model.half() + model.cuda()
- 对(query, doc) pairs打分排序 → 取topk

#### reranker/qwen3_reranker_vllm.py — Qwen3 Reranker vLLM版（约200行）

生成式精排：构造prompt → 只能回答"yes"/"no" → 取logprobs
```
yes概率 = exp(yes_logprob) / (exp(yes_logprob) + exp(no_logprob))
```
按概率降序 → 取topk

---

### 3.6 客户端层 client

- **llm_chat_client.py**：豆包API → RAG问答生成（格式：答案【引用编号】）
- **llm_local_client.py**：vLLM本地部署的Qwen3微调模型
- **llm_clean_client.py**：20线程并发LLM清洗PDF文本
- **llm_hyde_client.py**：HyDE假设文档生成（增强检索）
- **mongodb_config.py**：单例MongoDB连接（max_pool=100）
- **semantic_chunk_client.py**：语义切分HTTP客户端

---

### 3.7 服务端 server

#### server/semantic_chunk.py — 语义切分微服务（约180行，Port 6000）

核心算法：
1. m3e-small嵌入 → `SentenceTransformer.encode()`
2. 层次聚类 → `AgglomerativeClustering(metric="cosine", linkage="average")`
3. 按label聚合 → 小块合并(<50字符)

---

### 3.8 数据模型层 fields

- `ManualImages`：page, image_path, title
- `ManualInfo`：unique_id, metadata, page_content

---

### 3.9 问答对生成 gen_qa

#### gen_qa/run.py（约300行）

10步数据飞轮：
1. 读取原始QA对 + 扩展QA对
2. 收集同义表达
3. 9:1训练/测试划分
4. 关键词抽取（LLM）
5. 负样本添加（日常对话→"无答案"）
6. 写入 `train_qa_pair.json` + `test_qa_pair.json`

---

### 3.10 工具函数 utils

- **`merge_docs(docs1, docs2)`**：按parent_id去重，子文档→父文档升维
- **`post_processing(response, docs)`**：提取引用编号→匹配页码→获取关联图片

---

### 3.11 LLaMA-Factory 微调框架

对Qwen3进行LoRA微调 → 输出 `qwen3_lora_sft_int4/` → vLLM部署推理

---

## 第四章 面试高频问答（20题）

### Q1: 两个项目是什么关系？

两个完全独立的项目。NLU Agent处理控制指令（低延迟），RAG Code处理知识问答（高精度）。

### Q2: Function Call怎么实现200+函数精确匹配？

BERT粗排（200+→Top5，毫秒级）+ LLM精排（5个tools做最终选择+槽位提取）。

### Q3: 为什么不用End-to-End？

token开销大、推理慢、LLM容易选错。两阶段策略最优。

### Q4: BERT模型怎么训练的？

RoBERTa-wwm-ext全量微调，BertAdam(warmup)，Early Stopping。

### Q5: Redis在多轮对话中怎么用？

三个Key：改写历史(TTL=40s)、仲裁历史(TTL=60s)、上次服务信息(TTL=40s)，均截断到6轮。

### Q6: Query改写的核心规则？

指代消解、谓宾补全、弱相关不强制、防误改（字符重叠≥1/4）。

### Q7: "父子文档"双层切分策略是什么？

语义切分→父文档(大粒度)，RecursiveTextSplitter→子文档(小粒度)。子文档检索，父文档展示。

### Q8: 语义切分怎么做的？

m3e-small嵌入→余弦距离→AgglomerativeClustering层次聚类→按标签聚合。

### Q9: BM25和BGE-M3怎么配合？

BM25保下限（关键词精确匹配），BGE-M3提上限（语义相似），两路各自Top10→去重→精排Top5。

### Q10: BGE-M3为什么用sparse+dense？

Dense(1024维)捕获语义，Sparse(词权重)弥补专有名词不足。RRF融合无需手动调权。

### Q11: Cross-Encoder和Bi-Encoder区别？

Bi-Encoder分别编码（快，适合召回），Cross-Encoder拼接编码（准，适合精排）。

### Q12: RAG怎么评估？

RAGAS(ContextRecall/Precision) + 关键词命中率(Jaccard) + 语义相似度(text2vec) + 加权打分。

### Q13: 训练数据怎么生成？

gen_qa/run.py：文档生成QA→同义扩展→关键词抽取→负样本→9:1划分。

### Q14: MCP协议怎么用？

高德API包装为13个MCP工具，QQ音乐包装为1个。Client通过stdio协议连接Server。

### Q15: 为什么Milvus不是Faiss？

Milvus支持dense+sparse混合检索+RRF。Faiss只支持纯dense。

### Q16: 延迟怎么控制？

ThreadPoolExecutor并发、BERT毫秒级、LLM超时限制。端到端2-3秒。

### Q17: Function Call返回错误怎么办？

多层兜底：BERT Unknown置信度检测→Prompt强制Unknown→降级拒识/闲聊→异常catch。

### Q18: 改进方向？

B类路径接入RAG Code、多文档扩展、Agent反思机制、多模态检索。

### Q19: 微服务通信方式？

HTTP POST（服务间）+ Socket.IO（客户端长连接）+ MongoDB（数据共享）。

### Q20: 数据安全？

环境变量注入密钥、Redis TTL自动过期、MongoDB认证、拒识过滤。

---

## 第五章 两套独立场景包装方案

### 方案A：NLU Agent → 智能客服意图路由系统

| 原始 | 替换为 |
|------|--------|
| 车载语音助手 | 电商/电信在线客服 |
| 200+车载函数 | 200+客服业务函数 |
| 仲裁A/B/C/D | 业务办理/咨询/投诉/闲聊 |

### 方案B：RAG Code → 企业内部知识库问答

| 原始 | 替换为 |
|------|--------|
| Tesla手册 | 员工手册/报销制度 |
| 钥匙类型查询 | 年假计算/报销标准 |

两个方案从公司类型、业务场景、核心问题、性能要求四个维度完全区分。

---

## 第六章 部署手册

### NLU Agent

```bash
conda activate nlu && source config/config.ini
python train/reject_infer.py      # Port 8007
python train/intent_infer.py      # Port 8008
python function_call/chatnlu_infer.py  # Port 8009
python start.py                   # Port 8080
```

GPU：T4/RTX 2060以上，~2GB显存

### RAG Code

```bash
conda activate rag && source config.ini
mongod --port=27017 --dbpath=data/mongodb/data --fork
nohup python src/server/semantic_chunk.py &
vllm serve LLaMA-Factory-main/output/qwen3_lora_sft_int4 &
python build_index.py    # 首次
python infer.py           # 问答
```

GPU：A100/RTX 4090推荐，~24GB显存

---

> 📄 覆盖文件数：NLU Agent 40+ | RAG Code 30+ | 共计 70+ 文件逐一解读
