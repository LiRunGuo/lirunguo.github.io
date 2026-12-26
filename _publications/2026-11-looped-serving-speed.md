---
title: "What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness"
collection: publications
category: preprints
permalink: /publication/2026-11-looped-serving-speed
excerpt: 'Looped language models pay every per-layer overhead once per loop. Fusing the many small kernels behind rounding fences raises Ouro throughput 1.11–1.59x at batch 1 with bitwise-identical outputs, and Huginn serves 1.77–3.16x faster than the base engine.'
date: 2026-11-03
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2611.05150'
citation: 'Dezhen Lu, Runguo Li, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo, Lingxiang Gao (2026). &quot;What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness.&quot; arXiv:2611.05150.'
---

**Status:** arXiv preprint · **arXiv:** [2611.05150](https://arxiv.org/abs/2611.05150)

### Authors

Dezhen Lu, **Runguo Li**, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo, Lingxiang Gao.

### Overview

Looped language models apply one block of layers many times per token, so a serving engine pays every per-layer overhead once per loop. The paper measures serving for Ouro and Huginn-0125 in an open-source looped-model engine and grades each optimization, from bitwise-identical changes to those that require an accuracy check. At batch 1, the real cost is the 5,689 small kernels per token; fusing them behind rounding fences raises Ouro throughput 1.11–1.59x while 1,014 of 1,014 requests stay identical. Huginn serves 1.77–3.16x faster than the base engine, and Ouro reaches 1.65–2.15x.

**Full text:** [arXiv:2611.05150](https://arxiv.org/abs/2611.05150)
