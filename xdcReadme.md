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
train中
export PYTHONPATH=$PYTHONPATH:$PWD
cd /root/autodl-tmp/nlu_agent/train
python run.py --model bert --data intent
python run.py --model bert_tiny --data reject


训练完成之后在save文件夹中保存 检查点    （看看保存的模型）

export PYTHONPATH=$PYTHONPATH:$PWD
cd /root/autodl-tmp/nlu_agent/train
python /root/autodl-tmp/nlu_agent/train/intent_infer.py
/root/autodl-tmp/nlu_agent/train/reject_infer.py

