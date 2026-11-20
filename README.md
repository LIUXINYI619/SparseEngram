<h1 align="center">SparseEngram</h1>
<p align="center"><b>基于稀疏分布式记忆与情境线索启动的大语言模型持续学习</b><br>
Continual Learning for Large Language Models through Sparse Distributed Memory and Contextual Cue Priming</p>

SparseEngram 是一个**外部**持续学习框架：语言模型和语义编码器的参数在所有阶段保持不变，知识的积累只改变外部记忆。

- **信息写入**：输入材料 → 四字段情景记忆痕迹（scene engram）→ 双层记忆织网 → 稀疏分布式记忆写入
- **问题驱动检索**：问题 → 情境线索启动 → 语义选择与识别 → 稀疏联想回忆 → 排序后的支持材料 → 答案生成（可选：基于证据的新线索进入下一轮）

本项目参考 HippoRAG 的工程结构（配置对象、持久化存储、OpenAI 兼容客户端、评估流程、实验脚本），但**不是照搬代码**：所有模块按论文重新设计和实现，命名全部采用论文术语。

---

## 1. 与 HippoRAG 的对应关系（重构映射）

| HippoRAG | SparseEngram | 变化 |
|---|---|---|
| `HippoRAG` 类 (`HippoRAG.py`) | `SparseEngram` 类 (`SparseEngram.py`) | `index`→`ingest(docs, stage)`，`delete`→`withdraw`，`retrieve`→`recall`，`rag_qa`→`answer`，`get_graph_info`→`memory_report` |
| OpenIE（NER + 三元组） | `extraction/scene_engram_extractor.py` | 四字段情景记忆痕迹（主体项/关系项/目标项/场景项），场景条件必须在原文有依据 |
| chunk / entity / fact 三个 EmbeddingStore | `memory/memory_fabric.py` 双层记忆织网 | 概念情境层 + 经验证据层 + 显式映射 P_i（带场景标识） |
| igraph 知识图谱 + 同义边 | `memory/sparse_distributed_memory.py` | 固定存储位置、汉明半径激活 A(x)、计数 C_ji、负载 L_j |
| — | `memory/sparse_address.py` | 稀疏地址映射 φ：固定随机投影 + 取前 s 个坐标 |
| 事实检索 + DSPy 重排（识别记忆） | `retrieval/cue_priming.py` + `retrieval/recognition.py` | 情境线索启动（公式 5）+ 语言模型识别（只能返回已有标识） |
| Personalized PageRank | `retrieval/associative_recall.py` | 稀疏联想回忆，负载归一化支持度（公式 7） |
| IRCoT 多步检索 | `retrieval/pipeline.py` + `retrieval/clue_extraction.py` | 证据接地的线索、跨轮去重证据池、统一 token 预算 |
| rag_qa 提示词 | `retrieval/answer_generation.py` | 遵守问题的场景条件、引用材料、说明未解决的缺口 |
| EM / F1 / Recall@k | `evaluation/` | 另加：预算内召回、完整链召回、场景辨别、来源支持率、失败阶段归因、分阶段保持/吸收、地址重叠诊断 |
| `index_manifest.json` | `utils/state.py` 记忆清单 | 编码器 / 抽取器 / 地址配置变化时拒绝混用，可显式重建地址索引 |
| `StandardRAG` | 消融变体 `neither` | 无启动、无稀疏分布式记忆 |

## 2. 论文术语 ↔ 代码

| 论文 | 代码 |
|---|---|
| 四字段情景记忆痕迹 e_i=(u_i, r_i, v_i, c_i)（式 1） | `SceneEngram(subject, relation, target, scene)` |
| 场景项 c_i（时间、地点、事件阶段、适用条件） | `SceneItem(time, location, event_stage, condition)` |
| 双层记忆织网 | `DualLayerMemoryFabric`（`context` 概念情境层，`evidence` 经验证据层） |
| 映射 P_i、场景标识 | `fabric.passages_of(engram_id)`、`EvidenceLink(passage_id, scene_id, stage)` |
| z_i = Enc(text(e_i))，x_i = φ(z_i)（式 2） | `encoder.encode`、`SparseAddressMapper.map` |
| A(x) = {j : d_H(x, a_j) ≤ ρ}（式 3） | `SparseDistributedMemory.activate`、`activation_radius` |
| C_ji ← C_ji + 1（式 4），L_j | `sdm.write`、`sdm.count(j, i)`、`sdm.loads[j]` |
| γ(q)、g(q) | `ContextualCues.conditions`、`ContextualCues.confidence` |
| b(γ(q), c_i)，λ，prime_i(q)（式 5） | `SceneCompatibility.score`、`priming_weight`、`ContextualCuePriming.prime` |
| 候选预算 K，⌈K/2⌉ + ⌊K/2⌋ 并补齐 | `candidate_budget`、`ContextualCuePriming.candidate_pool` |
| R(q)、U(q)（式 6） | `RoundTrace.recognized`、`sdm.union_activation` |
| support_i(q)（式 7） | `sdm.support_scores` |
| d_H = 2(s − \|supp(x) ∩ supp(a)\|)（式 8），M·p_ρ | `hamming_distance`、`expected_activations`、`calibrate_radius` |
| 评估记录（附录 B） | `RecallTrace` / `RoundTrace` / `memory_report()` |

## 3. 实现中的设计决策

论文给出了机制和约束，下面这些是实现时做出的具体选择（都可以在代码中找到）：

1. **场景条件接地校验**：抽取出的场景条件必须在原文中有依据（年份必须原文出现），否则丢弃并记录到 `IngestionReport.dropped_scene_conditions`，以落实"不得用常识补充日期"。
2. **线索可靠性校验**：语言模型准备的线索只有在问题文本中有依据、且没有被标为歧义时才算可靠；规则提取的年份优先。不可靠的线索只进入评估记录，不影响得分。
3. **识别不能引入新事实**：候选以 `C1..Cn` 短标签呈现，结果映射回已有标识，其余一律丢弃；被标为场景冲突的候选不作为线索。
4. **重复与独立来源分开**：同一"记忆痕迹–来源"再次写入只记为一次重复事件；独立来源扩展 P_i，但不改变 C_ji。
5. **冲突保留**：同一场景下极性相反的陈述同时保存，用 `find_conflicts()` 报告，不会静默覆盖。
6. **撤回语义**：撤回一个来源只删除它在 P_i 中的链接；只有当某个记忆痕迹没有任何来源时，才删除它及其分布式条目。
7. **半径自动校准**：`activation_radius=None` 时，按解析式 M·p_ρ 选择使期望激活数达到 `target_activations` 的最小偶数半径。
8. **失败阶段归因**：`extraction / missing_candidate / recognition / empty_activation / distributed_recall / interference / answer_generation`，即标注证据最先丢失的阶段。
9. **成本计数**：每次模型调用都标明用途（抽取、线索准备、识别、线索抽取、答案生成），`usage_summary()` 按用途统计调用次数和 token。
10. **离线编码器**：`HashingEncoder` 不需要网络和模型权重，用于测试、冒烟运行和地址诊断。

## 4. 安装

建议使用独立的 Python 环境（本项目约束 `openai>=1.40,<3`，与 HippoRAG 的 `openai<4` / `transformers==4.45.2` 等依赖不同；模型权重目录可以共用，Python 环境分开管理）。

本机（Windows、RTX 4080 SUPER）已配置好的 GPU 环境：

```sh
cd SparseEngram
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv\Scripts\python -m pip install -e ".[web,local,nvembed,dev]" -c constraints/gpu-cu124.txt
```

`constraints/gpu-cu124.txt` 固定 `torch==2.5.1+cu124` 与 `transformers==4.45.2`（与 HippoRAG 环境相同，NV-Embed-v2 的模型代码在这个组合下可用）。不加约束时，新版 accelerate 会要求 torch ≥ 2.6，pip 会用 PyPI 上的 CPU 版 torch 替换掉 CUDA 版。

各可选依赖组：`web`（网页工作台：OpenAI 兼容接口、FastAPI、PDF/DOCX 解析）、`local`（sentence-transformers）、`nvembed`（NV-Embed-v2：transformers 4.42–4.45、accelerate、einops、sentencepiece、datasets）、`dev`（测试）。

需要 Python ≥ 3.10。使用 OpenAI 时设置 `OPENAI_API_KEY`（也可以在网页里填写密钥）。

## 5. 快速开始

```python
from sparseengram import SparseEngram

with SparseEngram(save_dir="outputs/demo", llm_name="gpt-4o-mini",
                  encoder_name="text-embedding-3-small") as engram:
    engram.ingest(["Project Atlas\nZhang San was responsible for Project Atlas in 2024."], stage=1)
    engram.ingest(["Project Atlas handover\nIn 2025, Zhang San was no longer responsible "
                   "for Project Atlas. Li Si took over the project."], stage=2)

    run = engram.answer(["Who was responsible for Project Atlas in 2024?"])
    result = run[0]
    print(result.answer)                       # 期望：Zhang San
    print(result.trace.cues["conditions"])     # {'time': '2024'}
    print(result.trace.rounds[0].conflicts)    # 2025 年的记忆痕迹被识别为场景冲突
    print(engram.memory_report())              # 记忆痕迹数、段落数、存储关联数、未覆盖数、位置负载分布
```

本地部署（vLLM / SGLang / Ollama 等 OpenAI 兼容服务 + sentence-transformers）：

```python
from sparseengram import EngramConfig, SparseEngram

config = EngramConfig(save_dir="outputs/local", llm_name="Qwen/Qwen2.5-7B-Instruct",
                      llm_base_url="http://localhost:8000/v1",
                      encoder_name="Transformers/BAAI/bge-m3", llm_json_mode=True)
engram = SparseEngram(config)
```

`encoder_name="hashing"` 使用离线哈希编码器（不需要网络）。

## 6. 分阶段写入、撤回、冲突与地址重建

```python
report = engram.ingest(docs, stage=3)        # 不传 stage 时自动为"最新阶段 + 1"
report.new_engrams, report.repeated_associations, report.coverage_failures

engram.withdraw([doc_text])                  # 撤回来源；仍有其他来源支持的记忆痕迹会保留
engram.find_conflicts()                      # 同一场景下的矛盾陈述
engram.describe_engram(engram_id)            # 四字段、证据链接、激活位置、是否覆盖失败
engram.address_diagnostic()                  # 语义相似度与地址重叠的相关性（4.3 节）
engram.rebuild_address_index(num_locations=8192)   # 改变地址配置时重写全部记忆痕迹
```

如果地址配置（D、s、M、ρ、种子）、编码器或抽取器与已存记忆不一致，构造函数会抛出 `MemoryConsistencyError`；只有地址配置变化时，可以设置 `rebuild_addresses_if_changed=True` 自动重建。

## 7. 运行实验

```sh
# 内置样例：论文中的 Zhang San / Project 例子，4 个写入阶段、10 个问题
python main.py --dataset sample

# 2x2 主比较 + 其他消融
python main.py --dataset sample --variants full,no_priming,no_sdm,neither,no_recognition,single_round

# 场景项移除消融（改变存储内容，使用独立的记忆目录）
python main.py --dataset sample --memory_variant no_scene

# HippoRAG 的数据集可以直接使用
cp ../hipporag/reproduce/dataset/musique* reproduce/dataset/
python main.py --dataset musique --num_stages 4 --max_questions 200
```

数据格式与 HippoRAG 相同：`reproduce/dataset/<name>_corpus.json`（`title`、`text`，可选 `stage`）和 `reproduce/dataset/<name>.json`（`question`、`answer`、`paragraphs`/`supporting_facts`/`contexts`，可选 `task_family`、`cue_group`）。

每个阶段写入后，对证据已经到达的问题重新评估，分别报告：

- 全体结果、**早期事实保持**（证据来自更早阶段）、**新事实吸收**（证据来自当前阶段）
- 按 `task_family`、`cue_group` 分组的结果
- 每个问题的评估记录：线索、语义排名与启动后排名、识别决策、激活位置、支持度、所选段落、轮数、答案、失败阶段
- 每次扩展后的记忆报告、模型调用次数与耗时、地址重叠诊断

报告写入 `outputs/<dataset>/report_*.json`。

### 消融变体（4.2 节）

| 变体 | 设置 | 说明 |
|---|---|---|
| `full` | — | 完整 SparseEngram |
| `no_priming` | `enable_cue_priming=False` | 启动调整为 0，候选池规则不变 |
| `no_sdm` | `enable_sparse_memory=False` | 识别后的记忆痕迹直接访问证据层 |
| `neither` | 两者都关闭 | 2×2 设计的基线 |
| `no_recognition` | `enable_recognition=False` | 候选池前 `recognition_fallback_top_k` 个直接作为线索 |
| `single_round` | `max_recall_rounds=1` | 只检索一轮 |
| `no_scene` | `use_scene_item=False` | 移除场景项（需要独立记忆，用 `apply_variant` 生成配置） |

检索阶段的变体共享同一份记忆；所有变体使用相同的语言模型、编码器、材料和最终证据 token 预算。

## 8. 主要配置（`EngramConfig`）

| 参数 | 默认值 | 论文符号 / 含义 |
|---|---|---|
| `address_dim` / `address_sparsity` | 1024 / 32 | D / s |
| `num_locations` | 4096 | M |
| `activation_radius` | `None`（自动校准） | ρ |
| `target_activations` | 48 | 自动校准时的期望激活数 M·p_ρ |
| `address_seed` | 7 | 地址初始化（投影和存储位置） |
| `priming_weight` | 0.2 | λ |
| `cue_preparation` | `"llm"` | `"llm"`（经接地校验）或 `"rule"` |
| `candidate_budget` | 24 | K |
| `recall_top_engrams` | 30 | 提供段落的最高支持度记忆痕迹数 |
| `max_recall_rounds` | 2 | 轮数上限 |
| `evidence_token_budget` | 2400 | 最终证据的统一 token 预算 |
| `max_evidence_passages` | 8 | 最终证据段落数上限 |
| `use_scene_item` | `True` | 场景项（关闭即场景移除消融） |
| `drop_ungrounded_scene_conditions` | `True` | 丢弃原文无依据的场景条件 |

## 9. 目录结构

```
SparseEngram/
├── main.py                         # 分阶段实验运行器（消融评测）
├── examples/                       # OpenAI / 本地部署 / 分阶段更新 / 论文示例计算
├── reproduce/dataset/              # sample 数据集（可放入 HippoRAG 的数据集）
├── src/sparseengram/
│   ├── SparseEngram.py             # 主类：写入、撤回、回忆、作答、报告（支持 memory_dir、只读打开）
│   ├── config.py                   # EngramConfig
│   ├── data_types.py               # SceneEngram、SceneItem、ContextualCues、评估记录
│   ├── ablation.py                 # 2x2 主比较与其他消融
│   ├── preprocessing.py            # 文档 → 段落：段落/句子/超长单句兜底切分，保留字符位置
│   ├── extraction/                 # 四字段情景记忆痕迹抽取（附录 A.1）
│   ├── memory/                     # 向量存储、双层记忆织网、稀疏地址、稀疏分布式记忆、版本快照
│   ├── retrieval/                  # 线索启动、识别、联想回忆、线索抽取、证据池、作答、流水线
│   ├── prompts/                    # 提示词库与 5 个模板（附录 A）
│   ├── llm/                        # 带用途计数的语言模型接口、OpenAI 兼容客户端、SQLite 缓存
│   ├── encoders/                   # Sentence Transformers / NV-Embed-v2 / OpenAI / 哈希编码器、ManagedEncoder
│   ├── evaluation/                 # 指标、失败归因、分阶段评估、地址诊断
│   ├── utils/                      # 文本、JSON、哈希、清单
│   └── web/                        # SparseEngram Studio
│       ├── app.py                  # HTTP 接口与启动入口（sparseengram-studio）
│       ├── service.py              # 管理记忆版本、远程模型、本地编码器与全部操作
│       ├── jobs.py                 # 串行任务队列、进度、取消、重启恢复
│       ├── documents.py            # TXT/MD/PDF/DOCX 解析与切分
│       ├── repository.py           # 资料、片段来源映射、任务、聊天记录（SQLite）
│       ├── settings.py             # 网页可修改的设置与本机密钥
│       └── static/                 # 网页（原生 ES 模块，无需构建）
└── tests/                          # 71 个离线测试（脚本化语言模型 + 哈希编码器）
```

## 10. 测试

```sh
python -m pytest tests -q
python examples/illustrative_calculation.py   # 离线复现 5.2 节的表 2 与支持度 0.75 / 0.25
```

测试覆盖：5.2 节示例（表 2、支持度 0.75/0.25、公式 8 的距离）、3.5 节启动示例（0.80/0.45）、候选池补齐规则、地址性质与解析关系、经验激活数与 M·p_ρ 的一致性、抽取接地校验、JSON 修复、重复写入不加权、独立来源扩展 P_i、撤回语义、冲突保留、持久化、清单不一致检测与重建、两轮链式回忆、全部消融变体、分阶段保持/吸收报告。

Studio 部分另外覆盖：TXT（含 GB18030）/PDF/DOCX 解析与切分位置、同批上传共享阶段与自动递增、共享片段在删除一份资料后保留、新版本替换只抽取变化的片段、部分失败与重试、任务取消后记忆保持原版本、重启时丢弃未完成版本并恢复资料状态、当前版本损坏时回退、更换编码器需重新编码（不重新调用抽取）、运行时编码器与检索设置即时生效、重建地址索引、连接测试、记忆探索接口、HTTP 安全检查与密钥不回传、NV-Embed-v2 适配器的指令与分批、编码器身份在加载前即可确定。

## 12. SparseEngram Studio（本地网页工作台）

网页、向量模型和记忆存储都在本机；大语言模型通过远程 API 调用。

```mermaid
flowchart TD
    A["浏览器：SparseEngram Studio"] --> B["本机 FastAPI 后端（127.0.0.1:8765）"]
    B --> C["SparseEngram 核心"]
    C --> D["本地向量模型（Sentence Transformers / NV-Embed-v2）"]
    C --> E["本地双层记忆与稀疏地址索引（版本目录）"]
    C --> F["远程大语言模型 API（OpenAI 兼容）"]
    B --> G["本地资料、聊天记录和任务记录（SQLite）"]
```

### 启动

双击仓库根目录的 `start_studio.bat`（数据保存在 `studio_data\`，可用环境变量 `SPARSEENGRAM_HOME` 改到别处），或者：

```sh
.venv\Scripts\sparseengram-studio --data-dir D:\SparseEngramData --open      # 或 python -m sparseengram.web
```

打开 http://127.0.0.1:8765 ，先到“模型设置”：

1. **远程大语言模型**：填写接口地址、模型名和密钥（或密钥环境变量名），点击“测试连接与结构化抽取”——会实际调用一次模型，并用内置样例检查它能否输出四字段情景记忆痕迹。
2. **本地语义编码器**：选择类型和模型（Hugging Face 名称或本地目录）、设备、精度、批量、最大长度、是否仅从本地文件加载。保存后在后台任务中加载，状态和错误显示在侧栏与设置页。
3. 到“资料管理”上传资料，写入完成后即可在“知识问答”提问。

数据目录内容：`settings.json`、`secrets.json`（网页里填写的密钥，只保存在本机，不会回传给浏览器）、`studio.db`（资料、片段来源映射、任务、聊天记录）、`files/`（原文件）、`memory/versions/`（记忆版本）、`llm_cache/`（模型响应缓存）。

### 四个主要页面

| 页面 | 内容 |
|---|---|
| 知识问答 | 问题、答案、参考原文（来源资料、页码、写入阶段、资料时间说明、场景是否相符、进入证据池的途径）、历史会话；每条回答标出实际调用远程模型的次数（按用途）和耗时。“仅检索原文”也会调用模型准备线索和识别候选，页面会明确显示 |
| 资料管理 | 上传（TXT、Markdown、带文字层的 PDF、DOCX）→ 提取文本 → 预览 → 切分 → 写入记忆 → 写入报告；写入阶段、资料时间说明、失败片段重试、上传新版本替换、撤回删除、版本历史 |
| 记忆探索 | 记忆痕迹的主体、关系、目标、场景条件及支持原文；激活的存储位置、共享位置最多的相邻记忆痕迹；情境冲突；记忆版本；地址诊断（语义相似度与地址重叠） |
| 运行诊断 | 每次问答的完整记录：情境线索（采用/未采用）、每一轮的语义排序与启动后排序对比、候选池、识别与冲突、激活位置、支持度、新增原文、结束原因、按用途的模型调用；以及多个检索变体的并排对比 |

### 可靠性设计

- **串行任务**：写入、撤回、替换、重建索引、重新编码、加载模型都进入后台队列依次执行，不会同时修改同一份记忆；页面可以查看进度、取消、重试。
- **版本目录＋提交标记**：每个写操作先把当前版本以硬链接方式复制成新目录（核心代码只用“写临时文件再替换”保存，因此不会改动旧版本的文件），在新目录中完成操作后重新打开并校验，写入 `COMMIT.json`，最后切换 `CURRENT`。任务失败、被取消或程序中断时，记忆保持在上一个完整版本；启动时会丢弃未提交的目录，并在当前版本文件校验不通过时回退到上一个完整版本。默认保留最近 3 个版本。
- **读写分离**：提问使用当前已提交版本的只读实例（`SparseEngram(..., read_only=True)`），写入期间仍可提问；新版本提交后才切换。
- **来源映射**：同一片段可以来自多份资料。撤回一份资料时，只删除没有其他资料引用的片段；记忆痕迹在没有任何来源时才删除。替换为新版本时，未改动的片段直接复用，不再调用模型抽取。
- **失败状态**：资料显示“可用 / 部分失败 / 失败”，并可只重试失败的片段。
- **阶段与时间分开保存**：写入阶段只表示资料到达的顺序；“资料时间说明”只作记录；上传时间不会被当作事实发生的时间。事实的时间条件只从原文中抽取，且必须在原文中有依据。
- **更换模型**：更换远程模型立即生效（抽取者按片段记录）。更换编码器模型会改变向量空间，需要“用新编码器重建记忆”：后台加载新模型、复用已有抽取结果重新编码全部资料、校验后切换。只改设备、精度、批量时直接重新加载。
- **本机访问**：服务只监听回环地址；拒绝 Host 头不是本机的请求（防 DNS 重绑定）；所有修改类请求必须带自定义请求头，跨站表单无法伪造。

### 本地编码器与 NV-Embed-v2

| 类型 | 用途 |
|---|---|
| `sentence-transformers` | 默认（`BAAI/bge-m3`，中英文均可，约 2.3 GB）；支持本地目录、revision、设备、精度、最大长度、缓存目录、仅本地文件、查询指令 |
| `nvembed` | NV-Embed-v2 专用适配：`trust_remote_code` 加载、问题使用 `Instruct: …\nQuery: ` 前缀、文档不加前缀、分批编码、L2 归一化 |
| `hashing` | 离线测试与调试 |
| `openai` | OpenAI 兼容的远程嵌入接口 |

直接填写 `nvidia/NV-Embed-v2` 会自动选择 NV 适配器；本地目录会根据 `config.json` 的架构自动识别。

NV-Embed-v2 约 7.9B 参数，float16 权重约 15.7 GB，16 GB 显卡放不下全部权重。设备选“自动”时，适配器按**当前实际空闲显存减 2 GiB** 决定放在 GPU 上的层数（Windows 下 CUDA 报告的空闲显存不含桌面、浏览器等其他程序占用的部分，所以同时参考 nvidia-smi），其余层留在内存、每批传到 GPU。如果放在 GPU 上的权重超过实际空闲显存，Windows 会把超出部分放进共享内存，速度会降到十分之一左右。可以在设置里用“GPU 权重显存上限”手动指定。模型代码需要 `transformers` 4.42–4.45 和 `datasets`。

本机实测（RTX 4080 SUPER，其他程序约占 3.9 GB 显存）：加载 10–14 秒；GPU 放 20 层、内存放 15 层；最大长度 512、批量 4 时，约 4.8 段/秒，峰值显存 10.3 GiB，单个问题编码约 0.65 秒。批量 16 不会更快，峰值显存却升到 14.4 GiB，所以建议批量 4。作为对比，`BAAI/bge-m3` 约 280 段/秒、显存约 2.3 GB；资料量大或需要频繁重建时，bge-m3 更实际。

模型缓存位于 `D:\hf_cache`（用户环境变量 `HF_HOME`）。Windows 未开启“开发人员模式”时不能创建符号链接，Hugging Face 缓存会改为直接保存文件。

### 验证情况

- 全部 71 个离线测试通过（脚本化语言模型＋哈希编码器）。
- 用无头浏览器检查了五个页面在真实数据下的渲染。
- 真实运行组合（本机 .venv：torch 2.5.1+cu124、transformers 4.45.2、sentence-transformers 5.7.0）：`BAAI/bge-m3` 在 RTX 4080 SUPER 上 float32 加载约 5 秒，显存约 2.3 GB，约 280 段/秒；远程 `gpt-4o-mini` 通过连接测试与结构化抽取；示例资料分 3 个阶段写入无失败；按年份区分的问题（2024 / 2025）和两步链式问题回答正确；重启后记忆完整加载。
- NV-Embed-v2：权重已下载到 `D:\hf_cache`，并按官方 SHA-256 校验；通过项目的适配器在 GPU 上加载和编码，检索排序正确，速度与显存见上一节。

## 11. 说明

- 论文是方法学框架，实证效果尚待验证；本实现提供完整流程和评估协议，不预设实验结论。
- `SourceSupported` 是词汇层面的代理指标（答案是否出现在所选材料中），复杂答案仍需要论文所述的盲评。
- 启用 `chunk_token_size` 切块时，金标准文档需要与切块后的段落一致，才能计算检索指标。
- HippoRAG 中的 Bedrock / Azure 专用客户端、Qdrant / Chroma / Milvus 后端和 MCP 服务器没有迁移；可以通过 OpenAI 兼容网关接入其他模型服务。
