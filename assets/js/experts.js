/*
 * Homepage figure: a small simulation of expert streaming for a MoE model.
 * Every step routes one token to TOP_K experts. Experts in the cache are hits;
 * the others are loaded and replace the least recently used ones.
 */
(function () {
  const root = document.getElementById("experts");
  if (!root) return;

  const EXPERTS = 120, CACHE = 36, TOP_K = 4, STEP_MS = 900, WINDOW = 50;
  const grid = root.querySelector(".experts__grid");
  const rate = root.querySelector("output");
  const button = root.querySelector("button");

  const cells = Array.from({ length: EXPERTS }, () => grid.appendChild(document.createElement("i")));

  /* A few experts are popular and most are rare, in shuffled positions. */
  const order = cells.map((_, i) => i);
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const weights = order.map((_, rank) => 1 / (rank + 1));
  const total = weights.reduce((a, b) => a + b, 0);

  function pick() {
    let r = Math.random() * total;
    for (let rank = 0; rank < EXPERTS; rank++) {
      r -= weights[rank];
      if (r <= 0) return order[rank];
    }
    return order[EXPERTS - 1];
  }

  let cache = order.slice(0, CACHE); /* least recently used first */
  const recent = [];

  function step() {
    const chosen = new Set();
    while (chosen.size < TOP_K) chosen.add(pick());
    const state = new Map();
    let hits = 0;
    chosen.forEach((e) => {
      const hit = cache.includes(e);
      if (hit) {
        hits++;
        cache = cache.filter((c) => c !== e);
      } else {
        cache.shift();
      }
      cache.push(e);
      state.set(e, hit ? "is-hit" : "is-loading");
    });
    recent.push(hits);
    if (recent.length > WINDOW) recent.shift();
    return state;
  }

  function draw(state) {
    const cached = new Set(cache);
    cells.forEach((cell, i) => {
      cell.className = state.get(i) || (cached.has(i) ? "is-cached" : "");
    });
    const hits = recent.reduce((a, b) => a + b, 0);
    rate.textContent = Math.round((100 * hits) / (recent.length * TOP_K)) + "%";
  }

  /* Warm the cache so that the first frame is already typical. */
  let state;
  for (let i = 0; i < 200; i++) state = step();
  draw(state);

  let timer = null;
  let paused = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let visible = true;

  function update() {
    const run = !paused && visible && !document.hidden;
    if (run && !timer) timer = setInterval(() => draw(step()), STEP_MS);
    if (!run && timer) {
      clearInterval(timer);
      timer = null;
    }
    button.textContent = paused ? "Play" : "Pause";
  }

  button.addEventListener("click", () => {
    paused = !paused;
    update();
  });
  document.addEventListener("visibilitychange", update);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      visible = entries[entries.length - 1].isIntersecting;
      update();
    }).observe(root);
  }
  update();
})();
