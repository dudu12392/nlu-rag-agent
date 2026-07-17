

cd /root/autodl-tmp/RAG
source activate rag
export PYTHONPATH=$PYTHONPATH:$PWD  # 设置PYTHONPATH环境变量，添加当前目录
export HF_ENDPOINT=https://hf-mirror.com  # 设置huggingface镜像源

export DOUBAO_API_KEY="ce30d113-fd0f-4341-ac99-fe1055611fd4" 
export DOUBAO_BASE_URL="https://ark.cn-beijing.volces.com/api/v3" 




python infer.py
运行（启动三个服务）source config.ini
python /root/autodl-tmp/RAG/build_index.py
python src/gen_qa/run.py
python /root/autodl-tmp/RAG/generate_sft_data.py

cd /root/autodl-tmp/RAG/RAG-Retrieval/rag_retrieval/train/reranker
bash train.sh


cd /root/autodl-tmp/RAG/LLaMA-Factory-main
bash train.sh



export DOUBAO_MODEL_NAME="doubao-seed-1-8-251228" # 设置模型名                     90
export DOUBAO_MODEL_NAME="deepseek-v3-2-251201" # 设置模型名
export DOUBAO_MODEL_NAME="doubao-seed-code-preview-latest" # 设置模型名
export DOUBAO_MODEL_NAME="deepseek-v3-1-250821" # 设置模型名
export DOUBAO_MODEL_NAME="doubao-seed-1-6-251015"                        90
export DOUBAO_MODEL_NAME="export doubao-seed-1-6-flash-250615"   
export DOUBAO_MODEL_NAME="glm-4-7-251222"
export DOUBAO_MODEL_NAME="kimi-k2-250905"



# 启动语义切分服务
nohup python src/server/semantic_chunk.py > log/semantic_chunk.log 2>&1 &
sleep 10

# 启动LLM总结服务
nohup vllm serve LLaMA-Factory-main/output/qwen3_lora_sft_int4 --max-model-len 8192 --gpu-memory-utilization 0.7 > log/qwen3-7b.log 2>&1 &
sleep 10

# 启动mongodb
cd /root/autodl-tmp/RAG
source activate rag
mongodb-7.0.20/bin/mongod --port=27017 --dbpath=/root/autodl-tmp/RAG/data/mongodb/data --logpath=/root/autodl-tmp/RAG/data/mongodb/log/mongodb.log --bind_ip=0.0.0.0 --fork















2. 配置环境变量（参考 config.ini）
在运行前设置（或执行 source config.ini，注意 config.ini 内含 API Key，勿提交到仓库）：
export PYTHONPATH=$PYTHONPATH:$PWDexport HF_ENDPOINT=https://hf-mirror.com# 豆包/DeepSeek 等 API（用于 LLM 清洗、对话等）export DOUBAO_API_KEY="your-api-key"export DOUBAO_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"export DOUBAO_MODEL_NAME="doubao-seed-1-8-251228"
3. 修改路径（如需要）
PDF 路径、数据/索引/模型路径在 src/constant.py 中配置（如 base_dir、pdf_path、各模型路径等）。
确保 data/Tesla_Manual.pdf 存在，或把 pdf_path 改为你的 PDF 路径。
4. 启动依赖服务
MongoDB（文档切分结果、图片元数据会写入 MongoDB）：
# 示例：根据你本机 MongoDB 安装方式调整mongod --port=27017 --dbpath=/root/autodl-tmp/RAG/data/mongodb/data --logpath=/root/autodl-tmp/RAG/data/mongodb/log/mongodb.log --bind_ip=0.0.0.0 --fork
语义切分服务（build_index 时 texts_split 会调用）：
nohup python src/server/semantic_chunk.py > log/semantic_chunk.log 2>&1 &# 等待服务就绪后再跑 build_index
（可选）本地 LLM 服务
若使用本地模型做清洗/对话，需先启动对应服务（如 vllm 等），并在相应 client 中配置地址。
二、运行步骤（推荐顺序）
Step 1：构建索引（必做，最先运行）
在项目根目录执行：
python build_index.py
该脚本会依次完成：
步骤	说明	产出
1. 解析 PDF	调用 load_pdf()，抽文本+图片，过滤页范围	data/processed_docs/raw_docs.pkl
2. 文本清洗	调用 request_llm_clean()（依赖 LLM API）	data/processed_docs/clean_docs.pkl
3. 文档切分	调用 texts_split()（语义切分 + 句子切分，写 MongoDB）	data/processed_docs/split_docs.pkl
4. 索引入库	构建 BM25、Milvus 等索引并做样例召回	内存/磁盘中的检索器及索引文件
若某一步的 pkl 已存在，会跳过该步直接加载，只执行后续步骤。
Step 2：交互式问答（推理）
索引构建完成后，运行：
python infer.py
流程：输入问题 → BM25 + Milvus(BGE-M3) 召回 → 去重合并 → BGE-M3 精排 → 取 top5 作为上下文 → 调用 LLM 生成答案 → 后处理与引用。
依赖：已生成的 BM25/Milvus 索引、精排模型路径（见 src/constant.py）、LLM 服务（如 llm_local_client 配置的本地或 API）。
Step 3（可选）：生成 SFT 训练数据
需要构造「问题-上下文-回答」训练数据时：
python generate_sft_data.py
会读取 data/qa_pairs/train_qa_pair.json 等，通过检索+精排+LLM 生成回答，写入 data/summary_data/、data/rerank_data/ 等。
Step 4（可选）：评估打分
在准备好测试问答对与关键词后：
python final_score.py
用于计算检索/回答质量相关指标（如 RAGAS、关键词命中、语义相似度等）。
其他（可选）：问答对扩充与划分
src/gen_qa/run.py：从文档生成/扩展问答对、划分训练/测试集等，依赖 clean_docs.pkl、API 等，按需运行。
三、项目结构概览
RAG/├── build_index.py          # 【先运行】解析 PDF → 清洗 → 切分 → 建索引├── infer.py                # 交互式 RAG 问答├── generate_sft_data.py    # 生成 SFT 训练数据├── final_score.py          # 评估脚本├── config.ini              # 环境变量与启动命令示例（含 API、服务）├── requirements.txt       # Python 依赖├── src/│   ├── constant.py         # 路径、模型等常量│   ├── parser/│   │   ├── pdf_parse.py    # PDF 解析、切分入口│   │   └── image_handler.py│   ├── client/             # LLM、MongoDB、语义切分等客户端│   ├── retriever/          # BM25、TFIDF、Faiss、Milvus│   ├── reranker/           # BGE-M3、Qwen3 精排│   ├── server/│   │   └── semantic_chunk.py  # 语义切分服务│   └── gen_qa/run.py       # 问答对生成与划分└── data/    ├── Tesla_Manual.pdf    # 原始 PDF（可替换）    ├── processed_docs/     # raw/clean/split_docs.pkl    ├── saved_index/        # BM25/Milvus 等索引    └── ...
