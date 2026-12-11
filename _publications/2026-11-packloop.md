---
title: "PackLoop: Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency"
collection: publications
category: preprints
permalink: /publication/2026-11-packloop
excerpt: 'Self-speculative decoding helps single requests on looped language models, but its gain shrinks as requests share a GPU. PackLoop packs speculative work into rows already being read, giving outputs identical to autoregressive decoding in FP32.'
date: 2026-11-23
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2611.30205'
citation: 'Runguo Li and Dezhen Lu. (2026). &quot;PackLoop: Row-Packed Self-Speculative Decoding for Looped Language Models under Concurrency.&quot; arXiv:2611.30205.'
citation_authors:
  - "Li, Runguo"
  - "Lu, Dezhen"
---

**Status:** arXiv preprint · **arXiv:** [2611.30205](https://arxiv.org/abs/2611.30205)

### Authors

Runguo Li (first author), Dezhen Lu.

### Overview

Looped language models reuse one block of weights several times per token, so standard decoding needs many sequential passes. Self-speculative decoding speeds up a single request, but its benefit shrinks as more requests share a GPU. The paper argues that the problem is how speculative work is arranged, not speculation itself. PackLoop speculates only within computation rows that are already being read, accumulates positions in deeper loops, reuses context-copy proposals, and sets its accumulation length with a closed-form rule based on a calibrated cost model. In FP32, its outputs match autoregressive decoding token for token, including under sampling and early exit. Across 164 load points, three GPUs, four Ouro models, and six benchmarks with contexts up to 32K tokens, PackLoop beats the best existing schedule at 161 points, with a median speedup of 1.25× (up to 1.76×).

**Full text:** [arXiv:2611.30205](https://arxiv.org/abs/2611.30205)
