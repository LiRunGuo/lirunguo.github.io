---
title: "Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning"
collection: publications
category: preprints
permalink: /publication/2026-12-refresh-or-reweight
excerpt: 'Off-policy error in LLM reinforcement learning has two sources: a lag between sampler and trainer weights, which a refresh removes, and a precision-related engine discrepancy, which persists. GRACE separates them online.'
date: 2026-12-01
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2612.02058'
citation: 'Runguo Li, Dezhen Lu, and Lingxiang Gao. (2026). &quot;Refresh or Reweight? Two Kinds of Training-Inference Mismatch in LLM Reinforcement Learning.&quot; arXiv:2612.02058.'
citation_authors:
  - "Li, Runguo"
  - "Lu, Dezhen"
  - "Gao, Lingxiang"
---

**Status:** arXiv preprint · **arXiv:** [2612.02058](https://arxiv.org/abs/2612.02058)

### Authors

Runguo Li (first author), Dezhen Lu, Lingxiang Gao.

### Overview

Off-policy error in LLM reinforcement learning has two distinct sources. One is a lag between the sampler's and the trainer's weights, which a weight refresh removes. The other is a precision-related engine discrepancy that persists after refreshes. The paper derives a bias bound tied to the probability mass above an importance-weight cap, and separates the two sources online using top-K log-probabilities from the inference engine. The method, GRACE, centers updates, refreshes the sampler when lag-related error exceeds a budget, and enables truncation when engine discrepancy grows. Across nine settings with Qwen3 models up to 8B parameters and FP8 and NVFP4 rollouts, GRACE achieves the highest accuracy in every setting, matches on-policy training with 7 to 9 times fewer refreshes under a stale sampler, and matches a lag-ratio trust region at 11% lower cost per step.

**Full text:** [arXiv:2612.02058](https://arxiv.org/abs/2612.02058)
