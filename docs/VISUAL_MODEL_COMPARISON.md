# 视觉模型：汉字形近字相似度实验阶段总结

更新日期：2026-09-30
现役代码目录：`/Users/dl14/Desktop/实习总结/视觉模型/`

## 1. 目标与当前结论

本阶段不做中文拼写纠错（CSC）或 NLP 下游任务复现，而是比较两类已训练表示在**汉字形近字检索**上的能力：

```text
PLOME：笔画序列 -> shape GRU -> 768 维结构表征
Glyce：二维多字体字形图 -> glyph CNN -> 视觉表征
```

核心问题不是“哪个模型分数更高”本身，而是：**笔画顺序是否足以描述人类感知的字形相似性？若不足，二维视觉信息能否改善？**

目前已经具备两边的独立特征抽取与评测脚本，但本机没有任何可加载的 PLOME/Glyce checkpoint，也没有 Glyce 字体资源。因此，尚未产生可解释的真实 cosine、Top-K、Recall@K 或 MRR 结果。下一步应在远程服务器的已有环境中加载 checkpoint 跑 benchmark，而不是继续扩展模型代码。

## 2. 统一评测资产与口径

两个项目使用完全相同的人工正样本文件：

```text
PLOME/data/character.txt
dlt_glyce/character.txt
```

已校验两文件内容一致，均为 25 组 TSV 字对，字段为“编号、字符 A、字符 B、主要视觉相似点”。其中包括：

```text
乃/及、未/末、土/士、人/入、己/已、已/巳、日/曰、木/本、王/玉、
大/太、天/夭、千/干、牛/午、刀/力、目/自、白/百、田/由、由/甲、
申/甲、开/井、口/囗、右/石、扔/奶、晴/睛、拆/折
```

这些均为人工定义的**视觉正样本**。两边最终比较应冻结以下规则：

1. 所有候选集合相同，且 Top-K 必须排除 query 自身。
2. 每个正样本双向计分，例如同时计 `未 -> 末` 和 `末 -> 未`。
3. 报告 Recall@1、Recall@5、Recall@10、MRR，以及逐对 cosine。
4. 随机负样本必须从同一候选池、同一随机种子生成并保存为独立文件；目前 PLOME 支持自动可复现随机负样本，Glyce 仅有两个命令行示例负样本，尚未完全统一。
5. 不应只比较均值。必须阅读困难案例和 Top-K：尤其是 `未/末`、`土/士`、`人/入` 等“笔画组成或顺序接近、但二维布局不同”的字对。

## 3. PLOME：独立 shape-GRU 基线

代码目录：`/Users/dl14/Desktop/实习总结/视觉模型/PLOME`

### 3.1 实际抽取路径

`shape_similarity.py` 只构建和恢复 PLOME 的独立 shape 分支：

```text
单个汉字
  -> finetune_src/stroke_data/zi_sk.txt 中的笔画字符串
  -> finetune_src/stroke_data/sk_vocab.txt 中的 stroke-sequence ID
  -> 10 位左侧补零的 skid2seq
  -> sk_emb/zisk_emb（7 行笔画符号 embedding）
  -> sk_emb/GRU 的 TF1 GRUCell / dynamic_rnn
  -> final_state，768 维 shape embedding
  -> cosine similarity / Top-K
```

它不构建 BERT、CSC 输出层或 transformer 输出，也不把 phonic 与 shape 分数融合。默认 `--mode shape`；`--mode phonic` / `both` 只是用于独立诊断，不应作为本阶段字形主结果。

checkpoint 必须包含以下 shape 变量：

```text
sk_emb/zisk_emb
sk_emb/GRU/rnn/gru_cell/gates/kernel
sk_emb/GRU/rnn/gru_cell/gates/bias
sk_emb/GRU/rnn/gru_cell/candidate/kernel
sk_emb/GRU/rnn/gru_cell/candidate/bias
```

### 3.2 已验证状态

2026-09-30 已运行只读诊断：

```text
shape_dictionary_characters: 7323
shape_vocabulary_size: 7053
shapeid2seq_shape: (7053, 10)
phonic_dictionary_characters: 41457
phonic_vocabulary_size: 419
phonicid2seq_shape: (419, 4)
checkpoint: not found
```

结论：字典和序列构造可读；本机没有 checkpoint，尚未验证远程 PLOME 权重是否含上述 GRU 参数，也没有真实实验分数。脚本会在参数缺失或 TensorFlow 版本不兼容时明确失败，不会用随机初始化权重返回结果。

### 3.3 服务器运行

PLOME 需要 Python 3 和 `tensorflow==1.14`（TF1 `tf.contrib.rnn.GRUCell`）。在远程服务器确认官方 checkpoint 的 `.index`、`.data-*` 等文件完整后执行：

```bash
cd /path/to/视觉模型/PLOME

# 先确认 checkpoint 路径与变量名
python shape_similarity.py --checkpoint /absolute/path/to/bert_model.ckpt --diagnose

# 单对 shape cosine
python shape_similarity.py --checkpoint /absolute/path/to/bert_model.ckpt 未 末

# 25 个视觉正样本 + 1,000 个确定性随机负样本
python shape_similarity.py \
  --checkpoint /absolute/path/to/bert_model.ckpt \
  --mode shape \
  --pairs-file data/character.txt \
  --random-negative 1000 \
  --seed 20260814

# 全词典 shape Top-K
python shape_similarity.py \
  --checkpoint /absolute/path/to/bert_model.ckpt \
  --mode shape --topk 未 --k 20
```

可另跑固定的 10 正样本 / 5 负样本 smoke test：

```bash
python shape_similarity.py \
  --checkpoint /absolute/path/to/bert_model.ckpt \
  --mode shape --benchmark
```

### 3.4 应如何解释 PLOME 结果

PLOME 的结果应被定位为“**基于笔画序列学习的汉字结构相似度 baseline**”，而非真正的二维视觉 encoder。若两个汉字映射到相同的 stroke string（文档已明确给出 `未/末`、`人/入` 等可能情况），两者必然进入完全相同的 GRU 输入，得到相同向量和 cosine `1.0`。这不是模型成功区分空间结构的证据，恰是后续二维模型应解决的限制。

## 4. Glyce：纯二维 glyph-CNN 表示

代码目录：`/Users/dl14/Desktop/实习总结/视觉模型/dlt_glyce`

### 4.1 实际抽取路径

`experiments/glyph_similarity.py` 直接提取 `CharGlyphEmbedding.glyph_cnn_model` 输出：

```text
BERT vocab.txt 的 token ID
  -> glyce/utils/render.py 按相同 ID 生成/索引字体灰度图
  -> GlyphGroupCNN
  -> 每个字体图表的 glyph feature
  -> 依源码顺序拼接多字体 feature
  -> cosine similarity / Top-K retrieval
```

它有意绕过 char-ID embedding、位置 embedding、归一化和 FC merge、BERT、额外 transformer 与下游任务头。因此评测的不是 `CharGlyphEmbedding` 的最终融合输出，而是尚未与字符 ID 融合的 learned visual feature。

### 4.2 必要条件与当前状态

- 必须使用与训练时相同的 Glyce JSON 配置、BERT `vocab.txt`、字体资源和 **Glyce fine-tuning checkpoint**。
- 传基础 BERT checkpoint 会被脚本拒绝，因为其不含训练后的 `glyph_embedder.glyph_encoder` 参数。
- 当前本地副本未包含 PyTorch 运行环境、Glyce 字体或 checkpoint，因此未运行真实 embedding 抽取和检索。
- 原始项目依赖较旧；应优先复用服务器上已经能加载 checkpoint 的环境，避免为此实验无关地升级 PyTorch/依赖。

### 4.3 服务器运行

```bash
cd /path/to/视觉模型/dlt_glyce

CUDA_VISIBLE_DEVICES=0 python3 experiments/glyph_similarity.py \
  --config glyce/configs/bq_glyce_bert.json \
  --checkpoint /absolute/path/to/bert_finetune_model.bin \
  --vocab /absolute/path/to/chinese_L-12_H-768_A-12 \
  --pairs character.txt \
  --queries '未,土,人' \
  --top-k 20 \
  --output outputs/glyce_shape_similarity.json
```

推理只涉及有限候选字和一次 CNN 前向，单卡即可；双卡 H100 对本阶段小规模 benchmark 没有必要。

## 5. 推荐执行顺序

1. 在远程 PLOME 环境运行 `--diagnose`，确认上传的权重路径与 5 个 shape GRU 变量均可见。
2. 运行 PLOME 的 25 正样本 + 固定随机负样本、以及 `未/土/人` 的 Top-20，保存完整终端输出。
3. 先判定 PLOME：若 Top-K 有可解释的结构近邻，则保留其为笔画序列 baseline；若 Top-K 整体混乱，则停止继续投入，不再优化该模型。
4. 用同一份正样本和冻结后的同一负样本集运行 Glyce，保存 JSON 报告与 Top-20。
5. 比较两模型在“相同/近似 stroke sequence 但不同布局”的困难对上的表现，形成“sequence structure -> 2D visual structure”的可证伪实验叙事。

## 6. 工作区与交接状态

| 事实面 | 状态 | 证据与处理 |
| --- | --- | --- |
| PLOME 代码 | `verified-current` | `shape_similarity.py`、字典与说明文档均在 `PLOME` 仓库；当前分支 `main`，本次审计时工作树干净。 |
| Glyce 代码 | `verified-current` | `experiments/glyph_similarity.py` 与 README 在 `dlt_glyce` 仓库；当前分支 `master`。 |
| 统一正样本 | `verified-current` | 两份 `character.txt` 均为 25 行且逐字节一致。 |
| PLOME 本地运行态 | `pending` | 诊断显示无 checkpoint，尚未实际 restore 或跑分。 |
| Glyce 本地运行态 | `pending` | 无字体、checkpoint 和可执行 PyTorch 环境，尚未实际跑分。 |
| 远程服务器权重 | `pending` | 用户已说明 PLOME 权重已上传，但本次未访问远程服务器，未验证文件完整性、变量名或数值结果。 |
| Git 同步 | `pending` | `dlt_glyce` 仍有未跟踪的 `character.txt`、`docs/plan0813.md`、`experiments/`；需提交并 push 才能由服务器 GitHub 拉取。 |
| 项目规则 / Agent memory | `not-applicable` | 两仓库均未发现项目级 `AGENTS.md` / `CLAUDE.md`；本次未写入跨会话记忆。 |

## 7. 已知限制与不应做的事

- 在 checkpoint 实际 restore 成功前，不要把脚本存在视为模型有效，也不要报告虚构分数。
- 不要把 PLOME 的 phonic 分支与 shape 分支相加后作为“字形分数”。
- 不要将 Glyce 的 char-ID 融合输出、BERT 最后一层或下游任务 hidden 当作纯 glyph visual embedding。
- 不要继续训练或大规模重写 PLOME；当前最有价值的是 checkpoint 下的真实分数与 Top-K。
- 正样本集合由人工视觉关系定义，不能拿该集合直接声称模型学到“读音相似”。
- 当前没有冻结的共享随机负样本文件，跨模型统计比较前应先补齐该评测工件。
