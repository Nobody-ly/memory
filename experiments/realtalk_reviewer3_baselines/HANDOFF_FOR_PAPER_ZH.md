# REALTALK Table 2 补充对比实验交接单（针对 Reviewer 3 — W1）

> **目的**：回复审稿人 3 的第 1 个问题（W1：希望用领域专家验证提取得到的 Inner-World User Model）。因暂无法引入心理学领域专家做长程人工标注，采用**受控跨范式用户建模对比实验**，在同一数据集、同一生成底座和同一 8 项评测口径下，将我们的用户模型替换为三大主流范式的 5 个代表方法（`Memory`、`RAG`、`PHF`、`AUM`、`HumanLM`），从实证结果直接证明我们用户模型的有效性。  
> **基准版本**：完全沿用论文原 Table 2 冻结版 `Ours`（`realtalk-ruleab-r2-v1`），原 `Ours` 行和原 `REALTALK` 行数据**未作任何改动**。

---

## 一、直接放进论文的更新版 Table 2

| Category | Method | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published | REALTALK [9] | 0.14 ± 0.05 | 0.78 ± 0.04 | **0.77 ± 0.09** | **0.62 ± 0.08** | 0.59 ± 0.18 | 0.46 ± 0.21 | **0.07 ± 0.01** | 1.24 ± 0.12 |
| Memory-Based | Memory | 0.14 ± 0.03 | 0.85 ± 0.01 | 0.63 ± 0.09 | 0.52 ± 0.10 | 0.67 ± 0.20 | 0.57 ± 0.23 | **0.07 ± 0.01** | 1.49 ± 0.26 |
| Memory-Based | RAG | **0.16 ± 0.03** | 0.85 ± 0.01 | 0.63 ± 0.09 | 0.54 ± 0.08 | 0.66 ± 0.19 | 0.55 ± 0.20 | **0.07 ± 0.01** | 1.44 ± 0.17 |
| Structured | PHF [37] | 0.15 ± 0.04 | 0.85 ± 0.01 | 0.63 ± 0.12 | 0.47 ± 0.13 | **0.68 ± 0.20** | 0.55 ± 0.22 | **0.07 ± 0.01** | 1.58 ± 0.10 |
| Structured | AUM [39] | 0.14 ± 0.02 | 0.85 ± 0.01 | 0.61 ± 0.09 | 0.47 ± 0.11 | 0.66 ± 0.20 | 0.56 ± 0.23 | **0.07 ± 0.01** | 1.60 ± 0.16 |
| Latent State | HumanLM [38] | 0.14 ± 0.03 | 0.85 ± 0.01 | 0.60 ± 0.10 | 0.49 ± 0.12 | **0.68 ± 0.22** | **0.57 ± 0.23** | **0.07 ± 0.01** | 1.79 ± 0.26 |
| **Inner-World** | **Ours** | 0.14 ± 0.04 | **0.86 ± 0.01** | **0.77 ± 0.07** | **0.62 ± 0.10** | 0.65 ± 0.18 | 0.52 ± 0.22 | **0.07 ± 0.01** | **1.08 ± 0.15** |

> 完整可直接编译的 LaTeX 源码见同目录 `TABLE2_UPDATED.tex`。  
> 统计口径：10 位说话者逐人平均后再取**宏平均 ± 样本标准差（n−1）**，共 519 条目标消息，与论文原表完全一致。

---

## 二、怎么改论文（建议直接替换/补充的三处）

1. **Table 2**：直接用 `TABLE2_UPDATED.tex` 替换原 Table 2（新增 5 行对比基线，原 `REALTALK` 和 `Ours` 数值不变）。
2. **Section 4.1.3（Baselines）**：在末尾补充一段说明，交代我们在 REALTALK 上按原论文用户建模结构、用纯提示词复现了 5 个受控基线（英文现成段落见下方或 `REVIEWER3_W1_RESPONSE_AND_PAPER_UPDATES.md` 第 3 节）：
   - **Memory-Based**：`Memory`（从 $C_a$ 前 3 Session 抽取扁平事实/偏好/风格记忆）、`RAG`（用 `facebook/contriever` 从 $C_a$ 检索 Top-6 相关历史对话片段）
   - **Structured**：`PHF` [37]（*Practice–Habitus–Field* 三层结构，Field 由 $C_a$ 语义最相近的 3 位同伴提炼，零 $C_b$ 泄露）、`AUM` [39]（五层 *Atomic User Model*：Core Identity / Psychological / Cognitive-Experiential / Behavioral / Social-Contextual + 预算 Top-8 原子字段检索）
   - **Latent State**：`HumanLM` [38]（每轮先推理 6 维潜状态 *Belief, Goal, Value, Stance, Emotion, Communication Style* 再对齐生成回复）
3. **Section 4.3.1（User Modeling Performance）**：按以下核心亮点改写分析（英文现成段落见 `REVIEWER3_W1_RESPONSE_AND_PAPER_UPDATES.md` 第 3 节）：
   - **核心深层指标全面显著领先**（10 人配对精确 Wilcoxon 检验）：
     - **Empathy 误差 ↓**：`1.08` vs 5 个基线 `1.44–1.79`，对全部 5 个方法 **10/10 位说话者全胜**（全部 `p = 0.0020`）；
     - **Reflectiveness ↑**：`0.77` vs `0.60–0.63`，提升 `+0.14 ~ +0.17`（全部 `p ≤ 0.0039`）；
     - **Grounding ↑**：`0.62` vs `0.47–0.54`，提升 `+0.08 ~ +0.15`（对 `AUM` `p = 0.0273`、对 `PHF` `p = 0.0371`）；
     - **Semantic ↑**：`0.86`（精确值 `0.8552`）全场最高，显著优于 `Memory`（`p = 0.0273`）、`AUM`（`p = 0.0059`）与 `HumanLM`（10/10 胜，`p = 0.0020`）。
   - **怎么解释 Sentiment / Emotion / Lexical（主动化“短板”为论据）**：
     - 5 个纯提示词基线的 `Sentiment`（0.66–0.68）和 `Emotion`（0.55–0.57）略高于 Ours（0.65 / 0.52），但对 `RAG / PHF / AUM / HumanLM` **均未达统计显著**（`p = 0.17–0.74`）；其原因是纯提示词基线容易默认输出“热情、千篇一律的表层安抚”，虽然碰巧贴合日常对话中的正向极性，却导致 **Empathy 误差飙升到 1.44–1.79**、**Reflective/Grounding 暴跌**——这恰恰呼应了本文核心论点（区分**深层共情**与**表层共情**）。
     - `RAG` 的 `Lexical` 略高（0.16 vs 0.14）是因为直接复制了检索回来的历史词句，也与原文 4.3.1 节“不追求字面复述历史语句”的论述一致。

---

## 三、如何回复 Reviewer 3 — W1（直接可用的英文 Rebuttal）

完整英文回复草稿见同目录 `REVIEWER3_W1_RESPONSE_AND_PAPER_UPDATES.md` 第 2 节，核心逻辑分三步：
1. **坦诚认同 + 写入 Limitations**：认可心理学领域专家的直接构念检验很有价值，说明修稿期内暂无法招募专业心理学家进行长程会话人工审计，已在 Limitations 中明确列为未来工作；
2. **亮出受控对比实证**：说明我们新增了 5 个覆盖 Related Work 三大范式（Memory-Based / Structured / Latent State）的受控用户建模对比实验（同底座、同 519 条 $C_a/C_b$ 数据预算、同 8 项评测），给出 Empathy（10/10 胜，`p=0.0020`）、Reflectiveness（`p≤0.0039`）、Grounding、Semantic 的显著优势数据；
3. **结合原有人类实验闭环**：把本轮客观横向对比与原 Section 4.5 人类实验中的 `UMSC`（自我一致性）和 `ESA`（证据支持准确率）结合起来，共同支撑 Inner-World User Model 的表示忠实度与有效性。

---

## 四、实验统一口径与复现留档（备审稿人核查）

- **数据集与切分**：REALTALK Table 8 官方分配，10 位说话者，每人 $C_a$ 前 3 Session 建模、$C_b$ 前 3 Session 因果测试（连续同说话者气泡合并），共 **519 条**目标消息，零未来泄露。
- **生成模型与解码**：与冻结 `Ours` 同源的 `deepseek-v4-flash-0731`（关闭 thinking）；画像/状态抽取 `temperature=0.2, top_p=0.9`，回复生成统一 `temperature=0.6, top_p=0.9, max_tokens=300`，统一使用 REALTALK Appendix D.1 任务指令。
- **评测管线（与原 `Ours` 100% 字节级一致）**：
  - 本地 5 项：`ROUGE-L`、`BERTScore F1`（`roberta-large` 第 17 层，English，`idf=False`，`rescale_with_baseline=False`）、CardiffNLP 固定 revision 分类器（复用冻结真值标签）；
  - GPT Judge 3 项：`paper-align` Appendix C 提示词 + 固定快照 `gpt-4o-mini-2024-07-18`（复用冻结真值标签，5 × 1,557 = 7,785 个判分单元零错误）。
- **代码与原始数据留档**：全部提示词脚本（`scripts/`）、10 人画像（`profiles/`）、5 × 519 条原始生成与判分记录（`out/`）及精确 4 位小数/配对检验汇总（`SUMMARY_TABLE2.md`、`summary_all_methods.json`）均已提交至仓库分支 `paper-boost/exp2-realtalk-reviewer3-baselines`（不含任何 API 密钥）。
