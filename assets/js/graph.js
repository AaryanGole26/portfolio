// The search section: a 3D graph of projects, tools, jobs and papers, and the search that runs over it.
// Search is TF-IDF with cosine similarity, computed here in the browser on every keystroke.
document.addEventListener('DOMContentLoaded', () => {
  const canvas = document.getElementById('graph');
  const input = document.getElementById('searchInput');
  const list = document.getElementById('results');
  const nodes = JSON.parse(document.getElementById('graphData').textContent);
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  const edges = nodes.flatMap((node) => (node.uses || []).map((id) => ({ a: node, b: byId.get(id) })));
  nodes.forEach((node) => { node.links = []; });
  edges.forEach((edge) => {
    edge.a.links.push(edge.b);
    edge.b.links.push(edge.a);
  });

  // Projects without a card on this page open their code instead.
  const follow = (href) => {
    if (href.startsWith('#')) document.dispatchEvent(new CustomEvent('reveal', { detail: href.slice(1) }));
    else window.open(href, '_blank', 'noopener');
  };

  const search = createSearch();
  const view = createView();
  connect();

  function createSearch() {
    const STOPWORDS = new Set('a an and are at build built can code do does for from has have he how i in is it know me my of on or project projects show the to use used uses using with who work your'.split(' '));
    // Words visitors use for things the data calls something else.
    const SYNONYMS = {
      postgres: 'postgresql', sql: 'postgresql', js: 'javascript', reactjs: 'react', nextjs: 'next', sklearn: 'scikit',
      llms: 'llm', ai: 'llm', ml: 'machine', cv: 'vision', stripe: 'payment', upi: 'payment', langchain: 'langgraph',
      evals: 'evaluation', rest: 'api', apis: 'api', container: 'docker', containers: 'docker', huggingface: 'transformers'
    };
    const stem = (word) => word.replace(/(ations?|ing|ers?|s)$/, (end) => (word.length - end.length > 3 ? '' : end));
    const tokenize = (text) => (text.toLowerCase().match(/[a-z0-9]+/g) || [])
      .filter((word) => !STOPWORDS.has(word))
      .map((word) => stem(SYNONYMS[word] || word));

    const documents = nodes.filter((node) => node.kind !== 'tool').map((node) => {
      const counts = new Map();
      const add = (text, weight, source) => tokenize(text).forEach((term) => {
        const entry = counts.get(term) || { weight: 0, source: null };
        entry.weight = Math.max(entry.weight, weight);
        entry.source = entry.source || source;
        counts.set(term, entry);
      });
      add(node.name, 1, null);
      node.links.forEach((tool) => add(tool.name, 0.9, tool.name));
      add(node.about, 0.8, null);
      add(node.words, 0.7, null);
      return { node, counts };
    });
    const terms = new Set(documents.flatMap(({ counts }) => [...counts.keys()]));
    const idf = new Map([...terms].map((term) => {
      const matches = documents.filter(({ counts }) => counts.has(term)).length;
      return [term, Math.log(1 + documents.length / matches)];
    }));

    return (query) => {
      const words = tokenize(query);
      if (!words.length) return [];
      // The last word may be half typed, so it also matches terms it begins.
      const last = words[words.length - 1];
      const expanded = words.map((word) => (terms.has(word) || word !== last || word.length < 2
        ? [word]
        : [...terms].filter((term) => term.startsWith(word))));

      const ranked = documents.map(({ node, counts }) => {
        let score = 0;
        const sources = new Set();
        expanded.forEach((options) => {
          const best = options.filter((term) => counts.has(term))
            .sort((x, y) => counts.get(y).weight * idf.get(y) - counts.get(x).weight * idf.get(x))[0];
          if (!best) return;
          const entry = counts.get(best);
          score += entry.weight * idf.get(best);
          if (entry.source) sources.add(entry.source);
        });
        const ceiling = expanded.reduce((sum, options) => sum + Math.max(1.2, ...options.map((term) => idf.get(term) || 0)), 0);
        return { node, score: score / ceiling, tools: [...sources] };
      }).filter((result) => result.score > 0.15).sort((x, y) => y.score - x.score);
      // Drops results that are far weaker than the best one.
      return ranked.filter((result) => result.score > ranked[0].score * 0.45).slice(0, 4);
    };
  }

  function createView() {
    const context = canvas.getContext('2d');
    let colors = {};
    const panel = document.querySelector('.explore-panel');
    let width = 0;
    let height = 0;
    let space = { left: 0, right: 0, radius: 0 };
    let yaw = 0.5;
    let pitch = -0.18;
    let targetYaw = null;
    let hovered = null;
    let selected = new Map();
    let focusEdges = new Set();
    let pulseStart = 0;
    let drag = null;
    let frame = null;
    let visible = true;
    let last = 0;
    // Grows from 0 to 1 as the graph unfolds on load.
    let open = reduceMotion.matches ? 1 : 0;

    layout();
    readColors();
    resize();

    // Spreads the graph out in 3D once: nodes repel, links pull. Seeded, so it is the same every visit.
    function layout() {
      let seed = 7;
      const random = () => {
        seed = (seed * 16807) % 2147483647;
        return seed / 2147483647 - 0.5;
      };
      nodes.forEach((node) => { node.p = [random() * 2, random() * 2, random() * 2]; });
      for (let step = 0; step < 260; step += 1) {
        const cool = 0.09 * (1 - step / 260);
        nodes.forEach((node) => { node.f = node.p.map((value) => -value * 0.55); });
        for (let i = 0; i < nodes.length; i += 1) {
          for (let k = i + 1; k < nodes.length; k += 1) {
            const d = nodes[i].p.map((value, axis) => value - nodes[k].p[axis]);
            const push = 0.11 / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 0.01);
            d.forEach((value, axis) => {
              nodes[i].f[axis] += value * push;
              nodes[k].f[axis] -= value * push;
            });
          }
        }
        edges.forEach(({ a, b }) => a.p.forEach((value, axis) => {
          const pull = (b.p[axis] - value) * 0.8;
          a.f[axis] += pull;
          b.f[axis] -= pull;
        }));
        nodes.forEach((node) => { node.p = node.p.map((value, axis) => value + node.f[axis] * cool); });
      }
      const reach = Math.max(...nodes.map((node) => Math.hypot(...node.p)));
      nodes.forEach((node) => { node.p = node.p.map((value) => value / reach); });
    }

    function readColors() {
      const style = getComputedStyle(document.body);
      Object.entries({ accent: 'accent', node: 'node', edge: 'link', ink: 'text-primary', soft: 'text-secondary', ground: 'bg-primary' })
        .forEach(([name, variable]) => { colors[name] = style.getPropertyValue(`--${variable}`).trim(); });
    }

    function resize() {
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      width = canvas.clientWidth;
      height = canvas.clientHeight;
      canvas.width = width * ratio;
      canvas.height = height * ratio;
      context.setTransform(ratio, 0, 0, ratio, 0, 0);

      const beside = getComputedStyle(canvas).position === 'absolute';
      const LABEL_ROOM = 56;
      const left = beside ? panel.getBoundingClientRect().right - canvas.getBoundingClientRect().left + 24 : 0;
      const right = width - (beside ? 16 : 0);
      // Turning and perspective reach 0.97 of the radius sideways, and slightly less up and down.
      const radius = beside
        ? Math.min((right - left) / 2 - LABEL_ROOM, height / 2 - 40) / 0.97
        : Math.min(width * 0.47, height * 0.5);
      space = { left, right, radius };
      schedule();
    }

    function project() {
      // Beside the panel, the graph turns inside the space that is left, so no part ever goes behind it.
      const { left, right, radius } = space;
      const [sinY, cosY, sinP, cosP] = [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)];
      nodes.forEach((node) => {
        const [x, y, z] = node.p;
        const x1 = x * cosY + z * sinY;
        const z1 = z * cosY - x * sinY;
        const y1 = y * cosP - z1 * sinP;
        const z2 = z1 * cosP + y * sinP;
        const scale = 1 / (1.55 - z2 * 0.55);
        node.x = (left + right) / 2 + x1 * radius * scale * 1.4 * open;
        node.y = height / 2 + y1 * radius * scale * 1.35 * open;
        node.depth = (z2 + 1) / 2;
        node.scale = scale * 1.5;
      });
    }

    // Things with more links are drawn larger.
    const sizeOf = (node) => (node.kind === 'tool' ? 3.4 : 6.5) * node.scale * (1 + Math.min(8, node.links.length) * 0.075);

    // Projects are discs, tools small discs, jobs rings and papers diamonds.
    const drawShape = (node, size, color) => {
      context.beginPath();
      if (node.kind === 'paper') {
        const reach = size * 1.25;
        context.moveTo(node.x, node.y - reach);
        context.lineTo(node.x + reach, node.y);
        context.lineTo(node.x, node.y + reach);
        context.lineTo(node.x - reach, node.y);
        context.closePath();
      } else {
        context.arc(node.x, node.y, node.kind === 'role' ? size - 1 : size, 0, 7);
      }
      if (node.kind === 'role') {
        context.strokeStyle = color;
        context.lineWidth = 3;
        context.stroke();
      } else {
        context.fillStyle = color;
        context.fill();
      }
    };

    const emphasis = (node) => {
      if (hovered) return node === hovered ? 1 : hovered.links.includes(node) ? 0.8 : 0;
      if (!selected.size) return null;
      return selected.has(node) ? selected.get(node) : 0;
    };

    function draw(time) {
      frame = null;
      const elapsed = Math.min(50, time - last);
      last = time;
      const moving = !reduceMotion.matches;
      if (open < 1) open += (1.002 - open) * Math.min(1, elapsed * 0.0028);
      if (open > 1) open = 1;
      if (moving && !drag) {
        if (targetYaw !== null) {
          let turn = (targetYaw - yaw) % (Math.PI * 2);
          if (turn > Math.PI) turn -= Math.PI * 2;
          if (turn < -Math.PI) turn += Math.PI * 2;
          yaw += turn * Math.min(1, elapsed * 0.003);
          if (Math.abs(turn) < 0.02) targetYaw = null;
        } else if (!hovered) {
          yaw += elapsed * 0.00006;
        }
      }
      project();
      context.clearRect(0, 0, width, height);

      edges.forEach((edge, index) => {
        const active = hovered ? edge.a === hovered || edge.b === hovered : focusEdges.has(edge);
        const quiet = hovered || selected.size;
        const depth = (edge.a.depth + edge.b.depth) / 2;
        const [ax, ay, bx, by] = [edge.a.x, edge.a.y, edge.b.x, edge.b.y];
        context.strokeStyle = active ? colors.accent : colors.edge;
        context.globalAlpha = active ? 1 : (quiet ? 0.5 + 0.5 * depth : 0.6 + 0.4 * depth);
        context.lineWidth = active ? 2.5 : 0.8 + depth;
        context.beginPath();
        context.moveTo(ax, ay);
        context.lineTo(bx, by);
        context.stroke();

        // Packets: always on the matched links, and now and then on the rest.
        const turn = Math.floor(time / 1600 + index * 0.37);
        if (!moving || !(active || (turn + index * 7) % 6 === 0)) return;
        const progress = active ? ((time - pulseStart) / 900 + index * 0.31) % 1 : (time / 1600 + index * 0.37) % 1;
        context.globalAlpha = Math.sin(progress * Math.PI) * (active ? 1 : 0.35 + 0.5 * depth);
        context.fillStyle = active ? colors.ink : colors.node;
        context.beginPath();
        context.arc(ax + (bx - ax) * progress, ay + (by - ay) * progress, active ? 4 : 2.4, 0, 7);
        context.fill();
      });

      // A ring spreads from each match when a search lands.
      const since = time - pulseStart;
      if (moving && !hovered && since < 1400) {
        selected.forEach((level, node) => {
          if (node.kind === 'tool') return;
          const progress = Math.max(0, since / 1400);
          context.globalAlpha = 0.9 * (1 - progress) ** 2;
          context.strokeStyle = colors.accent;
          context.lineWidth = 2;
          context.beginPath();
          context.arc(node.x, node.y, 12 + 90 * (1 - (1 - progress) ** 3), 0, 7);
          context.stroke();
        });
      }

      const taken = [];
      const ordered = [...nodes].sort((a, b) => a.depth - b.depth);
      ordered.forEach((node) => {
        const level = emphasis(node);
        const size = sizeOf(node) * (level ? 1.25 : 1);
        context.globalAlpha = 1;
        context.fillStyle = colors.ground;
        context.beginPath();
        context.arc(node.x, node.y, size + 2.5, 0, 7);
        context.fill();
        context.globalAlpha = level === 0 ? 0.3 + 0.25 * node.depth : level ? 1 : 0.35 + 0.65 * node.depth;
        drawShape(node, size, level > 0 && node.kind !== 'tool' ? colors.accent : node.kind === 'tool' && !level ? colors.node : colors.ink);
      });

      // Labels go on top, most important first, and give way where they would overlap.
      const rank = (node) => (emphasis(node) || 0) * 10 + (node.kind === 'tool' ? 0 : 1) + node.depth;
      [...nodes].sort((a, b) => rank(b) - rank(a)).forEach((node) => {
        const level = emphasis(node);
        if (node.kind === 'tool' && (level === 0 || (level === null && node.depth < 0.42))) return;
        if (open < 0.6) return;
        const important = node.kind !== 'tool';
        const px = Math.round((important ? 17 : 14.5) * (0.8 + 0.25 * node.depth) * (level ? 1.08 : 1));
        context.font = `${important ? 600 : 400} ${px}px "Schibsted Grotesk", sans-serif`;
        const labelWidth = context.measureText(node.name).width;
        const offset = sizeOf(node) * (level ? 1.25 : 1) + 7;
        const flip = node.x + offset + labelWidth > width - 8;
        const left = flip ? node.x - offset - labelWidth : node.x + offset;
        const box = [left - 3, node.y - px * 0.7, left + labelWidth + 3, node.y + px * 0.7];
        if (box[0] < space.left - 20 || taken.some((t) => box[0] < t[2] && box[2] > t[0] && box[1] < t[3] && box[3] > t[1])) return;
        taken.push(box);
        context.globalAlpha = level ? 1 : level === 0 ? 0.35 + 0.2 * node.depth : 0.4 + 0.6 * node.depth;
        context.lineWidth = 6;
        context.lineJoin = 'round';
        context.strokeStyle = colors.ground;
        context.strokeText(node.name, left, node.y + px * 0.34);
        context.fillStyle = important || level ? colors.ink : colors.soft;
        context.fillText(node.name, left, node.y + px * 0.34);
      });
      context.globalAlpha = 1;
      if (moving && visible) schedule();
    }

    function schedule() {
      if (!frame) frame = requestAnimationFrame(draw);
    }

    const nodeAt = (event) => {
      const rect = canvas.getBoundingClientRect();
      const [x, y] = [event.clientX - rect.left, event.clientY - rect.top];
      return nodes.map((node) => ({ node, d: Math.hypot(node.x - x, node.y - y) }))
        .filter(({ d }) => d < 22).sort((a, b) => a.d - b.d)[0]?.node || null;
    };

    canvas.addEventListener('pointerdown', (event) => {
      drag = { x: event.clientX, y: event.clientY, yaw, pitch, moved: false };
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener('pointermove', (event) => {
      if (drag) {
        const [dx, dy] = [event.clientX - drag.x, event.clientY - drag.y];
        if (Math.hypot(dx, dy) > 5) drag.moved = true;
        if (drag.moved) {
          targetYaw = null;
          hovered = null;
          yaw = drag.yaw + dx * 0.006;
          pitch = Math.max(-1, Math.min(1, drag.pitch + dy * 0.004));
        }
      } else if (event.pointerType === 'mouse') {
        hovered = nodeAt(event);
        canvas.style.cursor = hovered ? 'pointer' : 'grab';
      }
      schedule();
    });
    canvas.addEventListener('pointerup', (event) => {
      const node = drag && !drag.moved ? nodeAt(event) : null;
      drag = null;
      if (node) follow(node.href);
      schedule();
    });
    canvas.addEventListener('pointercancel', () => { drag = null; });
    canvas.addEventListener('pointerleave', () => {
      hovered = null;
      schedule();
    });

    new ResizeObserver(resize).observe(canvas);
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) schedule();
    }).observe(canvas);
    // The theme switch toggles a class on <body>.
    new MutationObserver(() => {
      readColors();
      schedule();
    }).observe(document.body, { attributes: true, attributeFilter: ['class'] });
    document.fonts?.ready.then(schedule);

    return {
      highlight(results) {
        selected = new Map();
        focusEdges = new Set();
        results.forEach(({ node, tools }, index) => {
          selected.set(node, 1 - index * 0.1);
          const reasons = node.links.filter((tool) => (tools.length ? tools.includes(tool.name) : index === 0));
          reasons.forEach((tool) => {
            selected.set(tool, 0.7);
            focusEdges.add(edges.find((edge) => edge.a === tool && edge.b === node));
          });
        });
        if (results.length) {
          // Turn the best match towards the viewer.
          const [x, , z] = results[0].node.p;
          targetYaw = Math.atan2(-x, z);
          pulseStart = performance.now();
        }
        schedule();
      }
    };
  }

  function connect() {
    const EXAMPLES = ['payments', 'rag pipeline', 'fastapi', 'computer vision', 'llm evaluation'];
    let timer = null;

    // The panel grows and shrinks to fit its results.
    const resizeFrom = (before) => {
      const after = list.offsetHeight;
      if (before === after || reduceMotion.matches) return;
      list.animate([{ height: `${before}px` }, { height: `${after}px` }], { duration: 380, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' });
    };

    const show = (query) => {
      const before = list.offsetHeight;
      const results = search(query);
      view.highlight(results);
      list.replaceChildren(...results.map(({ node, score, tools }) => {
        const item = document.createElement('li');
        item.className = `${node.kind}-dot`;
        const link = document.createElement('a');
        link.href = node.href;
        link.addEventListener('click', (event) => {
          event.preventDefault();
          follow(node.href);
        });
        const name = document.createElement('strong');
        name.textContent = node.name;
        const reason = document.createElement('span');
        reason.textContent = tools.length ? `Uses ${tools.slice(0, 3).join(', ')}` : node.about;
        const value = document.createElement('span');
        value.className = 'score';
        value.textContent = Math.min(1, score).toFixed(2);
        value.title = 'Match score, from 0 to 1';
        link.append(name, reason, value);
        item.append(link);
        return item;
      }));
      if (query.trim() && !results.length) {
        const item = document.createElement('li');
        item.className = 'none';
        item.textContent = 'Nothing here matches that. Press Enter to ask the assistant instead.';
        list.append(item);
      }
      resizeFrom(before);
    };

    // Until someone uses the search, it types examples to show what it does.
    const wait = (ms) => new Promise((resolve) => { timer = setTimeout(resolve, ms); });
    let playing = true;
    let touched = false;
    const demo = async () => {
      if (reduceMotion.matches) {
        input.value = EXAMPLES[0];
        show(EXAMPLES[0]);
        return;
      }
      await wait(1400);
      for (let turn = 0; playing; turn = (turn + 1) % EXAMPLES.length) {
        const text = EXAMPLES[turn];
        for (let length = 1; length <= text.length && playing; length += 1) {
          input.value = text.slice(0, length);
          await wait(70);
        }
        if (!playing) return;
        // Announcing the examples would talk over a screen reader, so only real searches are live.
        list.setAttribute('aria-live', 'off');
        show(text);
        await wait(4800);
      }
    };
    const stopDemo = () => {
      playing = false;
      clearTimeout(timer);
    };
    input.addEventListener('focus', () => {
      if (touched) return;
      touched = true;
      stopDemo();
      list.setAttribute('aria-live', 'polite');
      input.value = '';
    });
    input.addEventListener('input', () => show(input.value));
    // Results should not change under the pointer.
    list.addEventListener('pointerenter', stopDemo);
    document.getElementById('searchForm').addEventListener('submit', (event) => {
      event.preventDefault();
      const query = input.value.trim();
      if (query) document.dispatchEvent(new CustomEvent('ask', { detail: query }));
    });
    // The examples start when the section first comes into view.
    const seen = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      seen.disconnect();
      demo();
    }, { threshold: 0.3 });
    seen.observe(canvas);
  }
});
