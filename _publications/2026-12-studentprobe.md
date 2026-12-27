---
published: false   # hidden for now
title: "StudentProbe: What Survives Distillation in Training-Free Video Diffusion Acceleration"
collection: publications
category: preprints
permalink: /publication/2026-12-studentprobe
excerpt: 'Do training-free speedups designed for multi-step video diffusion teachers still work on distilled few-step students? StudentProbe compares each student to its own teacher and reaches 2.5–3.5× end-to-end speedup.'
date: 2026-12-07
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2612.10628'
citation: 'Runguo Li, Zhixuan Liang, Xuhan Sheng, et al. (2026). &quot;StudentProbe: What Survives Distillation in Training-Free Video Diffusion Acceleration.&quot; arXiv:2612.10628.'
citation_authors:
  - "Li, Runguo"
  - "Liang, Zhixuan"
  - "Sheng, Xuhan"
---

**Status:** arXiv preprint · **arXiv:** [2612.10628](https://arxiv.org/abs/2612.10628)

### Authors

Runguo Li (first author), Zhixuan Liang, Xuhan Sheng, Hongye Yang, Dezhen Lu, Chuangqi Li, Fei Shen, Chuang Yang, Xiaoshuai Hao, Li Zhang.

### Overview

The paper examines whether training-free speedups designed for slow, multi-step video diffusion teachers still work on distilled few-step students. StudentProbe compares each student to its own teacher. It finds that students keep their teachers' attention and feature structure, and that the sampling schedule and decoder and attention kernels limit the gains. This enables a quick on-student measurement that reaches 2.5–3.5× end-to-end speedup, with some cost in motion and aesthetic quality.

**Full text:** [arXiv:2612.10628](https://arxiv.org/abs/2612.10628)
