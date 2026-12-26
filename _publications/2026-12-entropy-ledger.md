---
published: false   # hidden for now
title: "Where Does the Entropy Go? An Entropy Ledger for Reinforcement Learning with Verifiable Rewards"
collection: publications
category: preprints
permalink: /publication/2026-12-entropy-ledger
excerpt: 'Part of the entropy drop in RL with verifiable rewards comes from which states the policy visits, not only from how updates reshape the next-token distribution. An entropy ledger separates the two terms, and WISE uses the split to control entropy.'
date: 2026-12-10
venue: 'arXiv preprint'
paperurl: 'https://arxiv.org/abs/2612.19194'
citation: 'Runguo Li. (2026). &quot;Where Does the Entropy Go? An Entropy Ledger for Reinforcement Learning with Verifiable Rewards.&quot; arXiv:2612.19194.'
citation_authors:
  - "Li, Runguo"
---

**Status:** arXiv preprint · **arXiv:** [2612.19194](https://arxiv.org/abs/2612.19194)

### Author

Runguo Li (single author).

### Overview

The paper argues that the entropy drop seen in reinforcement learning with verifiable rewards comes partly from the policy visiting different states, not only from how each update reshapes the next-token distribution. It introduces an entropy ledger that splits the measured entropy change into a within-state term and a selection term. Using this split, it builds WISE, a controller that holds the within-state term near zero and gates an adaptive entropy bonus on the selection term.

**Full text:** [arXiv:2612.19194](https://arxiv.org/abs/2612.19194)
