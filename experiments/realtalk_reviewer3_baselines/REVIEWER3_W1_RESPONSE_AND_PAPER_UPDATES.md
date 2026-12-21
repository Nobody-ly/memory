# REALTALK User-Modeling Baseline Comparison — Reviewer 3 (W1) Revision Package

## 1. Updated Table 2 (Ready for Paper)

| Category | Method | Lexical ↑ | Semantic ↑ | Reflective ↑ | Grounding ↑ | Sentiment ↑ | Emotion ↑ | Intimacy ↓ | Empathy ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published Baseline | REALTALK [9] | 0.14 ± 0.05 | 0.78 ± 0.04 | **0.77 ± 0.09** | **0.62 ± 0.08** | 0.59 ± 0.18 | 0.46 ± 0.21 | **0.07 ± 0.01** | 1.24 ± 0.12 |
| Memory-Based | Memory | 0.14 ± 0.03 | 0.85 ± 0.01 | 0.63 ± 0.09 | 0.52 ± 0.10 | 0.67 ± 0.20 | 0.57 ± 0.23 | **0.07 ± 0.01** | 1.49 ± 0.26 |
| Memory-Based | RAG | **0.16 ± 0.03** | 0.85 ± 0.01 | 0.63 ± 0.09 | 0.54 ± 0.08 | 0.66 ± 0.19 | 0.55 ± 0.20 | **0.07 ± 0.01** | 1.44 ± 0.17 |
| Structured | PHF [37] | 0.15 ± 0.04 | 0.85 ± 0.01 | 0.63 ± 0.12 | 0.47 ± 0.13 | **0.68 ± 0.20** | 0.55 ± 0.22 | **0.07 ± 0.01** | 1.58 ± 0.10 |
| Structured | AUM [39] | 0.14 ± 0.02 | 0.85 ± 0.01 | 0.61 ± 0.09 | 0.47 ± 0.11 | 0.66 ± 0.20 | 0.56 ± 0.23 | **0.07 ± 0.01** | 1.60 ± 0.16 |
| Latent State | HumanLM [38] | 0.14 ± 0.03 | 0.85 ± 0.01 | 0.60 ± 0.10 | 0.49 ± 0.12 | **0.68 ± 0.22** | **0.57 ± 0.23** | **0.07 ± 0.01** | 1.79 ± 0.26 |
| **Inner-World** | **Ours** | 0.14 ± 0.04 | **0.86 ± 0.01** | **0.77 ± 0.07** | **0.62 ± 0.10** | 0.65 ± 0.18 | 0.52 ± 0.22 | **0.07 ± 0.01** | **1.08 ± 0.15** |

### Key Statistical Highlights (Exact Paired Wilcoxon Signed-Rank Test Across $n=10$ Speakers)
- **Empathy Error ($\downarrow$)**: `Ours` (`1.08`) achieves the **lowest empathy error by a large margin**, beating all five prompt-based user-modeling baselines on **10/10 speakers** (`p = 0.0020` against every single baseline: −0.41 vs. Memory, −0.36 vs. RAG, −0.50 vs. PHF, −0.51 vs. AUM, −0.70 vs. HumanLM) and outperforming the fine-tuned REALTALK baseline (`1.24`).
- **Reflectiveness ($\uparrow$)**: `Ours` (`0.77`) outperforms all five prompt-based baselines by **+0.14 to +0.17** (`p = 0.0020` vs. Memory; `p = 0.0039` vs. RAG, PHF, AUM, and HumanLM).
- **Grounding ($\uparrow$)**: `Ours` (`0.62`) improves over all five prompt-based baselines by **+0.08 to +0.15** (reaching `p = 0.0273` vs. AUM and `p = 0.0371` vs. PHF).
- **Semantic Similarity ($\uparrow$)**: `Ours` (`0.8552`, rounded `0.86`) achieves the highest BERTScore among all methods, significantly surpassing Memory (`p = 0.0273`), AUM (`p = 0.0059`), and HumanLM (`10/10` speakers, `p = 0.0020`).
- **Surface Affect vs. Deep Psychological Alignment**: While prompt-based baselines show slightly higher Sentiment (`0.66–0.68` vs. `0.65`) and Emotion (`0.55–0.57` vs. `0.52`) match—differences that are statistically non-significant against RAG, PHF, AUM, and HumanLM (`p = 0.17–0.74`)—they exhibit substantially worse Empathy Error (`1.44–1.79` vs. `1.08`), Reflectiveness (`0.60–0.63` vs. `0.77`), and Grounding (`0.47–0.54` vs. `0.62`). This reflects their tendency to default to generic, overly warm surface responses rather than calibrating expression to the individual user's psychological state.

---

## 2. Ready-to-Use Rebuttal Response to Reviewer 3 (W1)

> **Reviewer 3 — W1**: *The main novelty of this work lies in the proposal of an inner-world user model. Have the authors considered including domain experts (e.g., psychologists) to validate the extracted inner-world user models? This validation would strengthen the paper's claims.*

**Draft Response:**

We thank the reviewer for this insightful suggestion. We fully agree that direct inspection of extracted inner-world user models by domain experts (e.g., licensed psychologists) would provide valuable construct-level validation of our psychological representations. Due to practical constraints in recruiting qualified psychology experts for longitudinal multi-session annotation during the revision period, we could not conduct a formal clinical/expert audit in this revision, and we have explicitly noted this in the revised Limitations section as an important direction for future work.

To rigorously validate the effectiveness and representational fidelity of our inner-world user model in the absence of expert annotation, we conducted a comprehensive controlled comparative study on **REALTALK** (Section 4.3, updated Table 2), replacing our inner-world user model with **five representative user-modeling baselines spanning all three paradigms** reviewed in Section 2.2:
1. **Memory-Based User Modeling**: `Memory` (flat textual historical memory extracted from prior sessions) and `RAG` (dense retrieval via `facebook/contriever` of top-6 relevant historical exchanges).
2. **Structured User Modeling**: `PHF` [37] (prompt-based reproduction of the three-level *Practice–Habitus–Field* hierarchy) and `AUM` [39] (prompt-based reproduction of the five-layer *Atomic User Model*—Core Identity, Psychological, Cognitive & Experiential, Behavioral, and Social-Contextual—with budgeted top-8 field retrieval).
3. **Latent State Modeling**: `HumanLM` [38] (prompt-based reproduction of six-dimension situational latent state alignment across *Belief, Goal, Value, Stance, Emotion,* and *Communication Style* prior to response generation).

All five baselines were evaluated under the **exact same backbone model, identical 3-session $C_a/C_b$ data budget (10 speakers, 519 target messages), identical causal history, and identical 8-metric evaluation protocol** as our method.

As shown in the updated Table 2, our inner-world user model achieves substantial, statistically consistent gains over every alternative user-modeling paradigm on the core deep-understanding and empathic-alignment metrics:
- **Empathy Error ($\downarrow$)**: `Ours` reduces empathy discrepancy to **1.08 ± 0.15**, outperforming all five baselines (**1.44–1.79**) on **10 out of 10 speakers** (exact paired Wilcoxon test, $p = 0.0020$ against every baseline).
- **Reflectiveness ($\uparrow$)**: `Ours` reaches **0.77 ± 0.07**, surpassing all five baselines (**0.60–0.63**) by +0.14 to +0.17 ($p \le 0.0039$ across all five baselines).
- **Grounding ($\uparrow$)**: `Ours` reaches **0.62 ± 0.10**, outperforming all five baselines (**0.47–0.54**) by +0.08 to +0.15 ($p = 0.0273$ vs. AUM, $p = 0.0371$ vs. PHF).
- **Semantic Similarity ($\uparrow$)**: `Ours` achieves the highest BERTScore (**0.86 ± 0.01** vs. 0.85 for all five prompt-based baselines and 0.78 for the fine-tuned REALTALK baseline).

Notably, although the five prompt-based baselines achieve competitive surface Sentiment/Emotion accuracy (0.66–0.68 / 0.55–0.57; differences vs. Ours are statistically non-significant for RAG, PHF, AUM, and HumanLM, $p \in [0.17, 0.74]$), they suffer severe degradation on Empathy Error, Reflectiveness, and Grounding because flat memory, static structured profiles, or uncoupled state reasoning tend to over-generate generic supportive surface replies. Combined with our human study metrics (UMSC and ESA in Section 4.5), these controlled cross-paradigm comparisons provide strong empirical evidence that our outside-in inner-world user model captures user-specific psychological representations more faithfully than memory-based, purely structured, and latent-state-only alternatives.

---

## 3. Ready-to-Paste Manuscript Updates

### Section 4.1.3 (Baselines — addition for REALTALK)
> For the experiment evaluating user-modeling performance on REALTALK (RQ2), in addition to the fine-tuned baseline reported in [9], we implement five controlled prompt-based user-modeling baselines under the identical backbone model, 3-session $C_a/C_b$ data budget, and evaluation protocol, covering all three paradigms in Section 2.2:
> (i) **Memory-Based**: *Memory* (flat textual facts, preferences, and style notes distilled from $C_a$) and *RAG* (top-6 dense retrieval of $C_a$ exchanges via `facebook/contriever` conditioned on recent $C_b$ context);
> (ii) **Structured**: *PHF* [37] (three-level *Practice–Habitus–Field* hierarchy with $C_a$-only peer-group field synthesis) and *AUM* [39] (five-layer *Atomic User Model* with budgeted top-8 field retrieval); and
> (iii) **Latent State**: *HumanLM* [38] (turn-level inference over six latent state dimensions—*Belief, Goal, Value, Stance, Emotion,* and *Communication Style*—prior to response generation).

### Section 4.3.1 (User Modeling Performance — updated discussion)
> Table 2 compares our inner-world user model against both the fine-tuned REALTALK baseline [9] and five controlled prompt-based user-modeling baselines spanning memory-based (*Memory*, *RAG*), structured (*PHF*, *AUM*), and latent-state (*HumanLM*) paradigms.
>
> Across all prompt-based baselines under the same backbone and data budget, our method achieves the strongest performance on **Semantic similarity (0.86)**, **Reflectiveness (0.77 vs. 0.60–0.63)**, **Grounding (0.62 vs. 0.47–0.54)**, and **Empathy Error (1.08 vs. 1.44–1.79)**, winning on 10/10 speakers for Empathy Error (exact paired Wilcoxon $p = 0.0020$ against every baseline) and on 9–10/10 speakers for Reflectiveness ($p \le 0.0039$).
>
> Interestingly, *RAG* attains slightly higher Lexical overlap (0.16 vs. 0.14) by copying surface phrasing from retrieved prior turns, and the five prompt-based baselines yield marginally higher Sentiment/Emotion match (0.66–0.68 / 0.55–0.57; differences mostly non-significant, $p > 0.17$). However, this comes at the cost of severely inflated Empathy Error (1.44–1.79) and markedly lower Reflectiveness and Grounding—demonstrating that flat memory, purely explicit profiles (*PHF*, *AUM*), and standalone state prompting (*HumanLM*) still fall into generic, overly warm *surface empathy*. By integrating an outside-in five-layer explicit profile with situational latent psychology and dual-perspective alignment, our inner-world user model recovers both authentic conversational grounding and calibrated empathy without over-fitting surface polarity.
