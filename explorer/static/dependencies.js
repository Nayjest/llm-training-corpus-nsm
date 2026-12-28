// Draw behind normal HTML links so the map also works with a keyboard.
(() => {
  const map = document.querySelector(".concept-map");
  const layer = map.querySelector("svg g");
  const links = JSON.parse(document.getElementById("map-links").textContent);
  const levels = [...map.querySelectorAll(".map-level")];
  const nodes = [...map.querySelectorAll("[data-node]")];
  const fold = document.getElementById("fold");
  const paths = links.map(([source, target, type]) => {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.classList.add(type);
    layer.append(path);
    return {source, target, path};
  });

  function draw() {
    const origin = layer.ownerSVGElement.getBoundingClientRect();
    const boxes = new Map();
    const positions = new Map();
    const rows = new Map();
    for (const node of nodes) {
      const level = node.closest("details");
      const visible = level.open ? node : level.querySelector("summary");
      if (!boxes.has(visible)) {
        const box = visible.getBoundingClientRect();
        boxes.set(visible, box);
        const row = rows.get(box.top) || {left: origin.width, right: 0};
        row.left = Math.min(row.left, box.left - origin.left);
        row.right = Math.max(row.right, box.right - origin.left);
        rows.set(box.top, row);
      }
      positions.set(node.dataset.node, boxes.get(visible));
    }
    for (const {source, target, path} of paths) {
      const a = positions.get(source), b = positions.get(target);
      if (a === b) {
        path.removeAttribute("d");
        continue;
      }
      const x = a.left + a.width / 2 - origin.left, u = b.left + b.width / 2 - origin.left;
      const down = b.top >= a.top;
      const y = (down ? a.bottom : a.top) - origin.top;
      const v = (down ? b.top : b.bottom) - origin.top;
      const mid = (y + v) / 2;
      let d = `M${x},${y}`;
      // Route a link that skips levels around the intermediate rows. Going
      // through a node would suggest a dependency that does not exist.
      const between = [...rows].filter(([top]) => top > Math.min(a.top, b.top) && top < Math.max(a.top, b.top));
      if (between.length) {
        const right = x + u >= origin.width;
        const lane = right
          ? Math.min(origin.width - 6, Math.max(x, u, ...between.map(([, r]) => r.right)) + 24)
          : Math.max(6, Math.min(x, u, ...between.map(([, r]) => r.left)) - 24);
        const gap = down ? 12 : -12;
        const corner = right ? 8 : -8;
        d += ` Q${x},${y + gap} ${x + corner},${y + gap} H${lane - corner}`;
        d += ` Q${lane},${y + gap} ${lane},${y + 2 * gap} V${v - 2 * gap}`;
        d += ` Q${lane},${v - gap} ${lane - corner},${v - gap} H${u + corner} Q${u},${v - gap} ${u},${v}`;
      } else if (a.top === b.top) {
        d += ` C${x},${y + 20} ${u},${y + 20} ${u},${b.bottom - origin.top}`;
      } else {
        d += ` C${x},${mid} ${u},${mid} ${u},${v}`;
      }
      path.setAttribute("d", d);
    }
    fold.textContent = levels.some(level => level.open) ? "Collapse levels" : "Expand levels";
  }

  let pending = false;
  function refresh() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }
  fold.hidden = false;
  fold.addEventListener("click", () => {
    const expand = !levels.some(level => level.open);
    levels.forEach(level => { level.open = expand; });
  });
  levels.forEach(level => level.addEventListener("toggle", refresh));
  new ResizeObserver(refresh).observe(map);
  draw();

  function trace(id) {
    const neighbours = new Set([id]);
    for (const {source, target, path} of paths) {
      const active = source === id || target === id;
      path.classList.toggle("traced", active);
      if (active) {
        neighbours.add(source);
        neighbours.add(target);
      }
    }
    map.classList.toggle("tracing", Boolean(id));
    nodes.forEach(node => node.classList.toggle("connected", neighbours.has(node.dataset.node)));
  }
  for (const node of nodes) {
    for (const event of ["pointerenter", "focusin"]) {
      node.addEventListener(event, () => trace(node.dataset.node));
    }
    for (const event of ["pointerleave", "focusout"]) {
      node.addEventListener(event, () => trace(null));
    }
  }
})();
