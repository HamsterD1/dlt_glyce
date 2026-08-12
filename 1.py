import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss

from glyce import GlyceConfig
from glyce import CharGlyceEmbedding, WordGlyceEmbedding

# 1. 创建配置
glyce_config = GlyceConfig()

# 2. 手动加载字符表（glyce 内置的字符集）
# 通常 glyce 会有一个预定义的字符表
from glyce.utils import load_char_dict

# 尝试加载内置字符表
char2idx, idx2char = load_char_dict()
glyce_config.char2idx = char2idx
glyce_config.idx2char = idx2char
glyce_config.vocab_size = len(char2idx)

print(f"Loaded {len(char2idx)} characters")

# 3. 使用字符级嵌入
glyce_embedding = CharGlyceEmbedding(glyce_config)

# 4. 准备输入
# 假设 input_ids 是字符索引列表
text = "我爱北京天安门"
input_ids = [char2idx.get(ch, 0) for ch in text]
input_ids = torch.tensor([input_ids])  # 添加 batch 维度

# 5. 前向传播
embedding, glyph_loss = glyce_embedding(input_ids)
print(f"Embedding shape: {embedding.shape}")
print(f"Glyph loss: {glyph_loss}")
