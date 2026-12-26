---
title: "Recency Is the Wrong Axis: A Negative Result on Windowed Deepest-Plane KV Caching in Looped Language Models"
collection: publications
category: preprints
permalink: /publication/2026-10-recency-wrong-axis
excerpt: 'Keeping only the deepest KV plane shrinks the cache of a looped language model, and a natural repair keeps every plane for recent positions. Across three looped models, the cost of sharing follows loop convergence and position, not recency.'
date: 2026-10-25
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2610.34436'
citation: 'Dezhen Lu, Runguo Li, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo (2026). &quot;Recency Is the Wrong Axis: A Negative Result on Windowed Deepest-Plane KV Caching in Looped Language Models.&quot; arXiv:2610.34436.'
---

**Status:** arXiv preprint · **arXiv:** [2610.34436](https://arxiv.org/abs/2610.34436)

### Authors

Dezhen Lu, **Runguo Li**, Zixiang Ni, Yuchen Tang, Xingquan Kong, Jiaxing Yang, Jiarui Guo.

### Overview

Looped language models store a key-value (KV) plane for each recurrent step, and keeping only the deepest plane shrinks the cache up to R-fold. A natural repair, RIPE, keeps every plane for the most recent positions and shares the deepest plane elsewhere. The paper shows that this repair acts on the wrong axis: across three looped models, the cost of sharing is set by how far the late loops have converged and by which positions share, not by recency. It recommends against recent-window repair without a per-model ripeness test.

**Full text:** [arXiv:2610.34436](https://arxiv.org/abs/2610.34436)
