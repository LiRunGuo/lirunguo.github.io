---
published: false   # hidden for now
title: "Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models"
collection: publications
category: preprints
permalink: /publication/2026-12-looplattice
excerpt: 'Pipelines existing block drafters for looped language models without retraining, so drafting continues while deeper loops verify earlier blocks. Single-request throughput rises by 16% on Ouro-1.4B and 26% on Ouro-2.6B over the fastest LoopMax rule per task.'
date: 2026-12-20
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2612.33353'
citation: 'Runguo Li and Zixiang Ni. (2026). &quot;Pipelining the Loop Lattice: Exact Block-Speculative Decoding for Looped Language Models.&quot; arXiv:2612.33353.'
citation_authors:
  - "Li, Runguo"
  - "Ni, Zixiang"
---

**Status:** arXiv preprint · **arXiv:** [2612.33353](https://arxiv.org/abs/2612.33353)

### Authors

**Runguo Li**, Zixiang Ni.

### Overview

Looped language models apply the same layers repeatedly to each token, and block drafters normally pause while the deeper loops verify a window of tokens. LoopLattice pipelines existing block drafters without retraining. The drafter reads the deepest key and value available at each prefix position, intermediate stages correct tentative tokens, and a confidence gate decides when the first stage should override the draft. Only the final stage commits tokens, in order, which preserves greedy autoregressive decoding in exact arithmetic. Across seven tasks on an H100, it improves single-request throughput over the fastest LoopMax rule per task by 16% on Ouro-1.4B and 26% on Ouro-2.6B in the same engine. Under load, a controller chooses between pipelined and round-based decoding.

**Full text:** [arXiv:2612.33353](https://arxiv.org/abs/2612.33353)
