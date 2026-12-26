---
title: "Where KV-Cache Error Lives in Looped Language Models: A Diagnostic Study of Ouro and Huginn"
collection: publications
category: preprints
permalink: /publication/2026-10-looped-kv-error
excerpt: 'A diagnostic study of where KV-cache storage error changes the next-token distribution in looped language models. Values carry 94% of the diagonal Fisher mass per unit of error, but keys, with larger quantization errors, dominate the measured KL.'
date: 2026-10-30
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2610.41825'
citation: 'Dezhen Lu, Runguo Li, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo, Lingxiang Gao (2026). &quot;Where KV-Cache Error Lives in Looped Language Models: A Diagnostic Study of Ouro and Huginn.&quot; arXiv:2610.41825.'
---

**Status:** arXiv preprint · **arXiv:** [2610.41825](https://arxiv.org/abs/2610.41825)

### Authors

Dezhen Lu, **Runguo Li**, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo, Lingxiang Gao.

### Overview

A looped language model keeps a key/value (KV) plane for each loop. The paper studies where storage error changes the next-token distribution and how shared-weight error accumulates, using Ouro-1.4B and Huginn-0125 with simulated quantization. Per unit of error, values carry 94% of the diagonal Fisher mass, but measured KL is dominated by keys, which have larger quantization errors. A cell-level allocator lowers one-step KL at 25–48% of BF16 bytes, while paired task-accuracy comparisons depend on the budget.

**Full text:** [arXiv:2610.41825](https://arxiv.org/abs/2610.41825)
