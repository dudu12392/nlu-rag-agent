source ~/.bashrc
cd /root/autodl-tmp/nlu_agent
conda activate nlu


cd /root/autodl-tmp/nlu_agent/train/data/intent && python visualize_data.py

看数据
/root/autodl-tmp/nlu_agent/train/run.py
/root/autodl-tmp/nlu_agent/train/models/bert.py
/root/autodl-tmp/nlu_agent/train/models/bert_tiny.py
/root/autodl-tmp/nlu_agent/train/core/optimization.py

训练

先 source /root/autodl-tmp/nlu_agent/config/config.ini

conda activate nlu
cd /root/autodl-tmp/nlu_agent
export PYTHONPATH=$PYTHONPATH:$PWD

cd /root/autodl-tmp/nlu_agent/train
python run.py --model bert --data intent
python run.py --model bert_tiny --data reject


训练完成之后在save文件夹中保存 检查点    （看看保存的模型）
conda activate nlu

cd /root/autodl-tmp/nlu_agent
source config/config.ini

cd /root/autodl-tmp/nlu_agent/train
python intent_infer.py
python reject_infer.py

 # ===========================================================
cd /root/autodl-tmp/nlu_agent
conda activate nlu
source config/config.ini
cd train
python intent_infer.py


cd /root/autodl-tmp/nlu_agent
conda activate nlu
source config/config.ini
cd function_call
python chatnlu_infer.py

curl -X POST http://127.0.0.1:8009/chatnlu-server/v1 \
  -H "Content-Type: application/json" \
  -d '{"query": "播放周杰伦的歌", "trace_id": "test001", "enable_dm": false}'