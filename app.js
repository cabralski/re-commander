/**
 * Commander Match — Tinder-style MTG commander recommender.
 * Client-side only. Online learning via centroid similarity.
 */

(function () {
  "use strict";

  // ── Config ────────────────────────────────────────────────────
  const SWIPE_THRESHOLD = 80;
  const MAX_ROTATE      = 12;
  const STACK_SIZE      = 3;
  const ALPHA           = 0.4;
  const EXPLORE_N       = 10;
  const EPSILON         = 0.15;
  const REC_COUNT       = 16;
  const TEMPORAL_DECAY  = 0.92;
  const MMR_LAMBDA      = 0.6;

  // ── State ─────────────────────────────────────────────────────
  let cards      = [];
  let vectors    = null;
  let dim        = 0;
  let scale      = 1;
  let N          = 0;

  let liked      = [];
  let passed     = [];
  let queue      = [];
  let queuePos   = 0;

  // ── DOM refs ──────────────────────────────────────────────────
  const $loader       = document.getElementById("loader");
  const $loadStatus   = document.getElementById("load-status");
  const $app          = document.getElementById("app");
  const $stack        = document.getElementById("card-stack");
  const $empty        = document.getElementById("empty-state");
  const $finalLiked   = document.getElementById("final-liked");
  const $btnRestart   = document.getElementById("btn-restart");
  const $swipeHints   = document.getElementById("swipe-hints");
  const $toast        = document.getElementById("toast");
  const $ratedCount   = document.getElementById("rated-count");
  const $confLabel    = document.getElementById("confidence-label");
  const $confFill     = document.getElementById("confidence-fill");
  const $recLike      = document.getElementById("rec-like");
  const $recDislike   = document.getElementById("rec-dislike");
  const $recLikeCnt   = document.getElementById("rec-like-count");
  const $recDislikeCnt = document.getElementById("rec-dislike-count");
  const $modal        = document.getElementById("modal-overlay");
  const $modalImg     = document.getElementById("modal-img");
  const $modalClose   = document.getElementById("modal-close");
  const $colorRadar   = document.getElementById("color-radar");
  const $cmcChart     = document.getElementById("cmc-chart");
  const $avgCmc       = document.getElementById("avg-cmc");
  const $historyLike  = document.getElementById("history-like");
  const $historyPass  = document.getElementById("history-pass");
  const $historyLikeCnt = document.getElementById("history-like-count");
  const $historyPassCnt = document.getElementById("history-pass-count");

  // ── Load data ─────────────────────────────────────────────────
  async function loadData() {
    $loadStatus.textContent = "Fetching commander database...";
    const resp = await fetch("commanders.json");
    const data = await resp.json();

    dim   = data.dim;
    scale = data.scale;
    N     = data.count;
    cards = data.cards;

    $loadStatus.textContent = "Decoding vectors...";
    const raw = atob(data.vectors_b64);
    const buf = new ArrayBuffer(raw.length);
    const view = new Uint8Array(buf);
    for (let i = 0; i < raw.length; i++) view[i] = raw.charCodeAt(i);
    vectors = new Int8Array(buf);

    $loadStatus.textContent = `${N} commanders loaded.`;
    setTimeout(startApp, 300);
  }

  // ── Vector helpers ────────────────────────────────────────────
  function getVec(idx) {
    const off = idx * dim;
    return vectors.subarray(off, off + dim);
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < dim; i++) s += a[i] * b[i];
    return s;
  }

  function vecNorm(a) {
    return Math.sqrt(dot(a, a));
  }

  function cosineSim(a, b) {
    const d = dot(a, b);
    const na = vecNorm(a);
    const nb = vecNorm(b);
    if (na === 0 || nb === 0) return 0;
    return d / (na * nb);
  }

  function cosineSimF32(a, centroid, cNorm) {
    let d = 0;
    for (let i = 0; i < dim; i++) d += a[i] * centroid[i];
    const na = vecNorm(a);
    if (na === 0 || cNorm === 0) return 0;
    return d / (na * cNorm);
  }

  // ── Recommendation engine ─────────────────────────────────────
  function shuffle(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  function expWeight(pos, total) {
    return Math.pow(TEMPORAL_DECAY, total - 1 - pos);
  }

  function getWeightedCentroid(indices) {
    if (indices.length === 0) return null;
    const c = new Float32Array(dim);
    let wSum = 0;
    for (let i = 0; i < indices.length; i++) {
      const w = expWeight(i, indices.length);
      const v = getVec(indices[i]);
      for (let d = 0; d < dim; d++) c[d] += v[d] * w;
      wSum += w;
    }
    for (let d = 0; d < dim; d++) c[d] /= wSum;
    return c;
  }

  function getLikedCentroid() {
    return getWeightedCentroid(liked);
  }

  function getPassedCentroid() {
    return getWeightedCentroid(passed);
  }

  function buildQueue() {
    const seen = new Set([...liked, ...passed]);
    const unseen = [];
    for (let i = 0; i < N; i++) {
      if (!seen.has(i)) unseen.push(i);
    }

    if (liked.length < EXPLORE_N) {
      shuffle(unseen);
      queue = unseen;
    } else {
      const lc = getLikedCentroid();
      const pc = getPassedCentroid();
      const centroid = new Float32Array(dim);
      for (let i = 0; i < dim; i++) {
        centroid[i] = lc[i] - ALPHA * (pc ? pc[i] : 0);
      }
      const cNorm = vecNorm(centroid);
      const scored = unseen.map(idx => ({ idx, score: cosineSimF32(getVec(idx), centroid, cNorm) }));
      scored.sort((a, b) => b.score - a.score);

      const topN = Math.min(100, scored.length);
      const top = scored.slice(0, topN);

      if (Math.random() < EPSILON && scored.length > topN) {
        const rest = scored.slice(topN);
        shuffle(rest);
        top.push(rest[0]);
      }
      shuffle(top);
      queue = top.map(s => s.idx);
    }
    queuePos = 0;
  }

  // ── Confidence ────────────────────────────────────────────────
  function calcConfidence() {
    if (liked.length < 2 || passed.length < 2) return 0;
    const lc = getLikedCentroid();
    const pc = getPassedCentroid();
    if (!lc || !pc) return 0;
    const sim = cosineSim(lc, pc);
    const separation = (1 - sim) / 2;
    const total = liked.length + passed.length;
    const ratingFactor = Math.min(total / 30, 1);
    return Math.round(separation * ratingFactor * 100);
  }

  function updateConfidence() {
    const pct = calcConfidence();
    $confLabel.textContent = pct + "% match";
    $confFill.style.width = pct + "%";
    $ratedCount.textContent = liked.length + passed.length;
  }

  // ── Color Identity ────────────────────────────────────────────
  const COLOR_MAP = { White: 'W', Blue: 'U', Black: 'B', Red: 'R', Green: 'G' };
  const COLOR_ORDER = ['W', 'U', 'B', 'R', 'G'];
  const COLOR_LABELS = { W: 'White', U: 'Blue', B: 'Black', R: 'Red', G: 'Green' };
  const COLOR_HEX = { W: '#f9fafb', U: '#3b82f6', B: '#1f2937', R: '#ef4444', G: '#22c55e' };

  function parseColors(card) {
    if (!card.COLORS) return [];
    return card.COLORS.split(',').map(c => COLOR_MAP[c.trim()]).filter(Boolean);
  }

  function parseCmc(card) {
    if (!card.MANA_COST) return 0;
    let cmc = 0;
    const matches = card.MANA_COST.match(/\{(.*?)\}/g);
    if (!matches) return 0;
    for (const m of matches) {
      const val = m.slice(1, -1);
      if (/^\d+$/.test(val)) cmc += parseInt(val);
      else if (val === 'X') continue;
      else cmc += 1;
    }
    return cmc;
  }

  function getColorCounts() {
    const counts = { W: 0, U: 0, B: 0, R: 0, G: 0 };
    for (const idx of liked) {
      const colors = parseColors(cards[idx]);
      for (const c of colors) counts[c]++;
    }
    return counts;
  }

  function getCmcCounts() {
    const counts = [0, 0, 0, 0, 0, 0]; // 1,2,3,4,5,6+
    for (const idx of liked) {
      const cmc = parseCmc(cards[idx]);
      const bucket = Math.min(Math.max(cmc, 1), 6) - 1;
      counts[bucket]++;
    }
    return counts;
  }

  function drawColorRadar() {
    const ctx = $colorRadar.getContext('2d');
    const w = $colorRadar.width;
    const h = $colorRadar.height;
    const cx = w / 2;
    const cy = h / 2;
    const radius = Math.min(w, h) / 2 - 20;

    ctx.clearRect(0, 0, w, h);

    // Draw pentagon grid
    const levels = 4;
    for (let lv = levels; lv >= 1; lv--) {
      const r = (radius / levels) * lv;
      ctx.beginPath();
      for (let i = 0; i < 5; i++) {
        const angle = (Math.PI * 2 / 5) * i - Math.PI / 2;
        const x = cx + r * Math.cos(angle);
        const y = cy + r * Math.sin(angle);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.strokeStyle = lv === levels ? '#d2d2d7' : '#e8e8ed';
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // Draw axes
    for (let i = 0; i < 5; i++) {
      const angle = (Math.PI * 2 / 5) * i - Math.PI / 2;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + radius * Math.cos(angle), cy + radius * Math.sin(angle));
      ctx.strokeStyle = '#e8e8ed';
      ctx.stroke();
    }

    // Draw data
    const counts = getColorCounts();
    const maxVal = Math.max(...Object.values(counts), 1);
    const points = COLOR_ORDER.map((c, i) => {
      const angle = (Math.PI * 2 / 5) * i - Math.PI / 2;
      const val = counts[c] / maxVal;
      return {
        x: cx + radius * val * Math.cos(angle),
        y: cy + radius * val * Math.sin(angle),
        color: c
      };
    });

    // Fill
    ctx.beginPath();
    points.forEach((p, i) => {
      if (i === 0) ctx.moveTo(p.x, p.y);
      else ctx.lineTo(p.x, p.y);
    });
    ctx.closePath();
    ctx.fillStyle = 'rgba(99, 102, 241, 0.2)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(99, 102, 241, 0.8)';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Draw dots
    points.forEach(p => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 4, 0, Math.PI * 2);
      ctx.fillStyle = COLOR_HEX[p.color];
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    });
  }

  function drawManaCurve() {
    const counts = getCmcCounts();
    const maxVal = Math.max(...counts, 1);
    const bars = $cmcChart.querySelectorAll('.cmc-fill');

    bars.forEach((bar, i) => {
      const pct = (counts[i] / maxVal) * 100;
      bar.style.height = pct + '%';
    });

    // Average CMC
    let totalCmc = 0;
    let totalCount = 0;
    counts.forEach((c, i) => {
      totalCmc += c * (i + 1);
      totalCount += c;
    });
    $avgCmc.textContent = totalCount > 0 ? (totalCmc / totalCount).toFixed(1) : '—';
  }

  function updateTasteVisuals() {
    drawColorRadar();
    drawManaCurve();
    updateHistory();
  }

  function updateHistory() {
    $historyLikeCnt.textContent = liked.length;
    $historyPassCnt.textContent = passed.length;

    if (liked.length === 0) {
      $historyLike.innerHTML = '<p class="rec-empty">No likes yet</p>';
    } else {
      $historyLike.innerHTML = '';
      liked.forEach(idx => {
        const card = cards[idx];
        const el = document.createElement('div');
        el.className = 'rec-card';
        el.innerHTML = `<img src="${card.PNG_FRONT || ''}" alt="" loading="lazy">`;
        el.addEventListener('click', () => showImageModal(card.PNG_FRONT));
        $historyLike.appendChild(el);
      });
    }

    if (passed.length === 0) {
      $historyPass.innerHTML = '<p class="rec-empty">No passes yet</p>';
    } else {
      $historyPass.innerHTML = '';
      passed.forEach(idx => {
        const card = cards[idx];
        const el = document.createElement('div');
        el.className = 'rec-card';
        el.innerHTML = `<img src="${card.PNG_FRONT || ''}" alt="" loading="lazy">`;
        el.addEventListener('click', () => showImageModal(card.PNG_FRONT));
        $historyPass.appendChild(el);
      });
    }
  }

  // ── Recommendations ───────────────────────────────────────────
  function mmrSelect(scored, k) {
    if (scored.length <= k) return scored;
    const selected = [];
    const candidates = scored.map(s => ({ ...s }));

    while (selected.length < k && candidates.length) {
      let bestIdx = 0;
      let bestVal = -Infinity;

      for (let i = 0; i < candidates.length; i++) {
        const relevance = candidates[i].score;
        let maxSim = 0;

        for (const s of selected) {
          const a = getVec(candidates[i].idx);
          const b = getVec(s.idx);
          const d = dot(a, b);
          const nb = vecNorm(b);
          const sim = nb === 0 ? 0 : d / (vecNorm(a) * nb);
          if (sim > maxSim) maxSim = sim;
        }

        const val = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * maxSim;
        if (val > bestVal) {
          bestVal = val;
          bestIdx = i;
        }
      }

      selected.push(candidates.splice(bestIdx, 1)[0]);
    }
    return selected;
  }

  function updateRecommendations() {
    const seen = new Set([...liked, ...passed]);

    if (liked.length >= 2) {
      const lc = getLikedCentroid();
      const cNorm = vecNorm(lc);
      const scored = [];
      for (let i = 0; i < N; i++) {
        if (!seen.has(i)) scored.push({ idx: i, score: cosineSimF32(getVec(i), lc, cNorm) });
      }
      scored.sort((a, b) => b.score - a.score);
      const topPool = scored.slice(0, REC_COUNT * 3);
      const diversified = mmrSelect(topPool, REC_COUNT);
      renderRecRow($recLike, $recLikeCnt, diversified);
    } else {
      $recLike.innerHTML = '<p class="rec-empty">Rate cards to get recommendations</p>';
      $recLikeCnt.textContent = "0";
    }

    if (passed.length >= 2) {
      const pc = getPassedCentroid();
      const cNorm = vecNorm(pc);
      const scored = [];
      for (let i = 0; i < N; i++) {
        if (!seen.has(i)) scored.push({ idx: i, score: cosineSimF32(getVec(i), pc, cNorm) });
      }
      scored.sort((a, b) => b.score - a.score);
      const topPool = scored.slice(0, REC_COUNT * 3);
      const diversified = mmrSelect(topPool, REC_COUNT);
      renderRecRow($recDislike, $recDislikeCnt, diversified);
    } else {
      $recDislike.innerHTML = '<p class="rec-empty">Rate cards to get recommendations</p>';
      $recDislikeCnt.textContent = "0";
    }
  }

  function renderRecRow($container, $countEl, items) {
    $countEl.textContent = items.length;
    $container.innerHTML = "";
    items.forEach(({ idx, score }) => {
      const card = cards[idx];
      const pct = Math.round(Math.max(0, Math.min(1, score)) * 100);
      const el = document.createElement("div");
      el.className = "rec-card";
      el.innerHTML = `
        <img src="${card.PNG_FRONT || ""}" alt="" loading="lazy">
        <span class="rec-prob">${pct}%</span>
      `;
      el.addEventListener("click", () => showImageModal(card.PNG_FRONT));
      $container.appendChild(el);
    });
  }

  // ── Swipe UI ──────────────────────────────────────────────────
  let topCard   = null;
  let startX    = 0;
  let startY    = 0;
  let currentX  = 0;
  let dragging  = false;
  let dragDir   = null;

  function renderStack() {
    $stack.innerHTML = "";

    if (queuePos >= queue.length) {
      buildQueue();
      if (queue.length === 0) { showEmpty(); return; }
    }

    for (let i = 0; i < STACK_SIZE && queuePos + i < queue.length; i++) {
      const idx = queue[queuePos + i];
      const card = cards[idx];
      const el = createCardEl(card, i);
      $stack.appendChild(el);
    }

    topCard = $stack.firstElementChild;
    if (topCard) bindDrag(topCard);
  }

  function createCardEl(card, stackPos) {
    const el = document.createElement("div");
    el.className = "card";
    el.style.zIndex = STACK_SIZE - stackPos;
    el.style.transform = `scale(${1 - stackPos * 0.04}) translateY(${stackPos * 8}px)`;
    if (stackPos > 0) el.style.filter = "brightness(0.92)";

    const imgSrc = card.PNG_FRONT || "";
    const hasBack = !!(card.PNG_BACK);

    el.innerHTML = `
      <div class="card-label like">LIKE</div>
      <div class="card-label pass">PASS</div>
      <div class="card-img"><img src="${imgSrc}" alt="" loading="lazy"></div>
      ${hasBack ? `<button class="card-flip-btn" data-flipped="false" title="Flip card">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M17 1L21 5L17 9"/><path d="M3 11V9C3 6.79 4.79 5 7 5H21"/>
          <path d="M7 23L3 19L7 15"/><path d="M21 13V15C21 17.21 19.21 19 17 19H3"/>
        </svg>
      </button>` : ""}
    `;

    if (hasBack) {
      const flipBtn = el.querySelector(".card-flip-btn");
      const img = el.querySelector(".card-img img");
      flipBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const flipped = flipBtn.dataset.flipped === "true";
        img.src = flipped ? card.PNG_FRONT : card.PNG_BACK;
        flipBtn.dataset.flipped = flipped ? "false" : "true";
      });
    }

    return el;
  }

  // ── Pointer events ────────────────────────────────────────────
  document.addEventListener("mousemove", e => {
    if (!dragging || !topCard) return;
    if (!dragDir) {
      const dx = Math.abs(e.clientX - startX);
      const dy = Math.abs(e.clientY - startY);
      if (dx > 8 || dy > 8) dragDir = dx > dy ? 'h' : 'v';
    }
    if (dragDir !== 'h') return;
    currentX = e.clientX - startX;
    applyDragVisual(topCard, currentX);
  });

  document.addEventListener("mouseup", () => {
    if (!dragging || !topCard) return;
    finishDrag(topCard);
  });

  function bindDrag(el) {
    el.addEventListener("touchstart", e => {
      const t = e.touches[0];
      dragging = true;
      startX = t.clientX;
      startY = t.clientY;
      currentX = 0;
      dragDir = null;
      el.style.transition = "none";
    }, { passive: true });

    el.addEventListener("touchmove", e => {
      if (!dragging) return;
      const t = e.touches[0];
      if (!dragDir) {
        const dx = Math.abs(t.clientX - startX);
        const dy = Math.abs(t.clientY - startY);
        if (dx > 8 || dy > 8) dragDir = dx > dy ? 'h' : 'v';
      }
      if (dragDir !== 'h') return;
      currentX = t.clientX - startX;
      applyDragVisual(el, currentX);
    }, { passive: true });

    el.addEventListener("touchend", () => {
      if (!dragging) return;
      finishDrag(el);
    });

    el.addEventListener("mousedown", e => {
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      currentX = 0;
      dragDir = null;
      el.style.transition = "none";
    });
  }

  function applyDragVisual(el, x) {
    const rotate = (x / window.innerWidth) * MAX_ROTATE;
    el.style.transform = `translateX(${x}px) rotate(${rotate}deg)`;
    const likeLabel = el.querySelector(".card-label.like");
    const passLabel = el.querySelector(".card-label.pass");
    const progress  = Math.min(Math.abs(x) / SWIPE_THRESHOLD, 1);
    if (x > 0) { likeLabel.style.opacity = progress; passLabel.style.opacity = 0; }
    else       { passLabel.style.opacity = progress; likeLabel.style.opacity = 0; }
  }

  function finishDrag(el) {
    dragging = false;
    if (dragDir === 'h' && Math.abs(currentX) >= SWIPE_THRESHOLD) {
      animateOut(el, currentX > 0 ? "right" : "left");
    } else {
      el.style.transition = "transform .4s ease";
      el.style.transform = "translateX(0) rotate(0)";
      el.querySelector(".card-label.like").style.opacity = 0;
      el.querySelector(".card-label.pass").style.opacity = 0;
    }
    dragDir = null;
  }

  function animateOut(el, dir) {
    const offX = dir === "right" ? window.innerWidth : -window.innerWidth;
    el.style.transition = "transform .6s ease, opacity .6s ease";
    el.style.transform = `translateX(${offX}px) rotate(${dir === "right" ? 30 : -30}deg)`;
    el.style.opacity = "0";
    el.style.pointerEvents = "none";

    const idx = queue[queuePos];
    if (dir === "right") swipeRight(idx);
    else                 swipeLeft(idx);

    setTimeout(() => {
      queuePos++;
      renderStack();
    }, 600);
  }

  function swipeRight(idx) {
    liked.push(idx);
    showToast("Liked");
    onRate();
  }

  function swipeLeft(idx) {
    passed.push(idx);
    onRate();
  }

  function onRate() {
    updateConfidence();
    updateRecommendations();
    updateTasteVisuals();
  }

  // ── Image modal ───────────────────────────────────────────────
  function showImageModal(src) {
    if (!src) return;
    $modalImg.src = src;
    $modal.classList.remove("hidden");
  }

  function hideModal() {
    $modal.classList.add("hidden");
    $modalImg.src = "";
  }

  $modalClose.addEventListener("click", hideModal);
  $modal.addEventListener("click", e => {
    if (e.target === $modal) hideModal();
  });

  // ── Keyboard ──────────────────────────────────────────────────
  document.addEventListener("keydown", e => {
    if (!$modal.classList.contains("hidden")) {
      if (e.key === "Escape") hideModal();
      return;
    }
    if (e.key === "ArrowRight") { if (topCard) animateOut(topCard, "right"); }
    if (e.key === "ArrowLeft")  { if (topCard) animateOut(topCard, "left"); }
    if (e.key === "f") { if (topCard) flipCurrentCard(); }
  });

  function flipCurrentCard() {
    if (!topCard) return;
    const flipBtn = topCard.querySelector(".card-flip-btn");
    if (flipBtn) flipBtn.click();
  }

  // ── Empty state ───────────────────────────────────────────────
  function showEmpty() {
    $stack.innerHTML = "";
    $swipeHints.style.display = "none";
    $finalLiked.textContent = liked.length;
    $empty.classList.remove("hidden");
  }

  $btnRestart.addEventListener("click", () => {
    liked.length = 0;
    passed.length = 0;
    $empty.classList.add("hidden");
    $swipeHints.style.display = "";
    buildQueue();
    renderStack();
    updateConfidence();
    updateRecommendations();
    updateTasteVisuals();
  });

  // ── Toast ─────────────────────────────────────────────────────
  let toastTimer = null;
  function showToast(msg) {
    $toast.textContent = msg;
    $toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $toast.classList.add("hidden"), 800);
  }

  // ── Init ──────────────────────────────────────────────────────
  function startApp() {
    $loader.classList.add("hidden");
    $app.classList.remove("hidden");
    buildQueue();
    renderStack();
    updateConfidence();
    updateRecommendations();
    updateTasteVisuals();
  }

  loadData();
})();
