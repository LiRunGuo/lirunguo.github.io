---
published: false   # hidden for now
title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving"
collection: publications
category: preprints
permalink: /publication/2026-12-run-exact-rest-compressed
excerpt: 'Hybrid LLMs have a fixed-size recurrent state that engines either duplicate at full precision or compress. StateTier keeps running state in fp32 and stores resting copies as int8, reaching up to 2.2× the throughput of SGLang’s best exact configuration.'
date: 2026-12-04
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2612.07603'
citation: 'Runguo Li, Dezhen Lu, and Lingxiang Gao. (2026). &quot;Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving.&quot; arXiv:2612.07603.'
citation_authors:
  - "Li, Runguo"
  - "Lu, Dezhen"
  - "Gao, Lingxiang"
---

**Status:** arXiv preprint · **arXiv:** [2612.07603](https://arxiv.org/abs/2612.07603)

### Authors

Runguo Li (first author), Dezhen Lu, Lingxiang Gao.

### Overview

Serving hybrid language models is limited by their fixed-size recurrent state. Engines either duplicate that state at full precision, which limits concurrency, or compress it, which sacrifices reasoning accuracy. StateTier keeps each request's running state in fp32, and stores resting copies as int8 checkpoints in a shared memory pool. The authors report preserved accuracy and up to 2.2× the throughput of SGLang's best exact configuration.

**Full text:** [arXiv:2612.07603](https://arxiv.org/abs/2612.07603)
