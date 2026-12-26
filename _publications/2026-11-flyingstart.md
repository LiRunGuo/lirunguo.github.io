---
published: false   # hidden for now
title: "FlyingStart: Learned Cross-Token Warm Starts for Fixed-Point Decoding in Recurrent-Depth Language Models"
collection: publications
category: preprints
permalink: /publication/2026-11-flyingstart
excerpt: 'Recurrent-depth language models iterate each token to a fixed point from random noise. FlyingStart predicts a better starting point from the previous token, keeping accuracy while cutting decoding layers by about 14–19%.'
date: 2026-11-25
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2611.34492'
citation: 'Runguo Li, Dezhen Lu, and Zixiang Ni. (2026). &quot;FlyingStart: Learned Cross-Token Warm Starts for Fixed-Point Decoding in Recurrent-Depth Language Models.&quot; arXiv:2611.34492.'
citation_authors:
  - "Li, Runguo"
  - "Lu, Dezhen"
  - "Ni, Zixiang"
---

**Status:** arXiv preprint · **arXiv:** [2611.34492](https://arxiv.org/abs/2611.34492)

### Authors

Runguo Li (first author), Dezhen Lu, Zixiang Ni.

### Overview

Recurrent-depth language models run an iterative computation for each token, starting from random noise. FlyingStart instead starts each token's iteration from a point predicted from where the previous token's iteration stopped, after a learned change of coordinates. The prediction is computed analytically on a frozen model at small cost, and the stopping rule is unchanged, so accuracy is preserved while fewer iterations are needed. On Huginn-0125, FlyingStart matches the strongest training-free baseline's accuracy with roughly 14–19% fewer decoding layers, raises batched throughput by 16–18% across two serving engines, and adds 10–14% more speedup when combined with self-speculative decoding. A contraction analysis predicts the iteration savings across four models.

**Full text:** [arXiv:2611.34492](https://arxiv.org/abs/2611.34492)
