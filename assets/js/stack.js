// The small scenes in the tech stack boxes (styles in stack.css).
// Each one runs by itself while it is on screen, and hands over when someone points at it.
document.addEventListener('DOMContentLoaded', () => {
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scene = (name) => document.querySelector(`[data-scene="${name}"]`);

  // Calls next() every so often, but only while the card is visible and nobody is using it.
  function runWhileIdle(card, every, next) {
    if (reduceMotion) return;
    let timer = null;
    let visible = false;
    let inUse = false;
    const sync = () => {
      clearInterval(timer);
      timer = visible && !inUse ? setInterval(next, every) : null;
    };
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    }, { threshold: 0.4 }).observe(card);
    const use = (value) => () => {
      inUse = value;
      sync();
    };
    card.addEventListener('pointerenter', use(true));
    card.addEventListener('pointerleave', use(false));
    card.addEventListener('focusin', use(true));
    card.addEventListener('focusout', use(false));
  }

  initAttention(scene('attention'));
  initEditor(scene('editor'));
  initDrawer(scene('drawer'));
  initPipeline(scene('pipeline'));

  // ---------- AI: self-attention over one sentence. The weights are picked by hand to show the idea. ----------
  function initAttention(card) {
    const WORDS = ['The', 'server', 'restarted', 'because', 'it', 'ran', 'out', 'of', 'memory'];
    // For each word: the words it looks at, as [index, weight].
    const LOOKS_AT = [
      [[1, 0.8], [0, 0.2]],
      [[2, 0.6], [0, 0.25], [8, 0.3]],
      [[1, 0.75], [3, 0.35], [2, 0.2]],
      [[2, 0.65], [5, 0.5], [8, 0.3]],
      [[1, 0.9], [2, 0.3], [8, 0.25]],
      [[6, 0.6], [4, 0.5], [8, 0.45]],
      [[5, 0.7], [8, 0.55], [7, 0.35]],
      [[6, 0.7], [8, 0.6]],
      [[5, 0.5], [6, 0.55], [1, 0.45]]
    ];
    const svg = card.querySelector('svg');
    const note = card.querySelector('.attention-note');
    const LEFT = 104;
    const RIGHT = 316;
    const rowY = (index) => 24 + index * 47;
    const add = (name, attributes, content) => {
      const element = document.createElementNS('http://www.w3.org/2000/svg', name);
      Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
      if (content) element.textContent = content;
      svg.append(element);
      return element;
    };

    const lines = LOOKS_AT.flatMap((targets, from) => targets.map(([to, weight]) => {
      const y1 = rowY(from);
      const y2 = rowY(to);
      return { from, to, weight, path: add('path', { d: `M${LEFT + 12} ${y1}C${LEFT + 110} ${y1} ${RIGHT - 110} ${y2} ${RIGHT - 12} ${y2}` }) };
    }));
    const column = (x, anchor) => WORDS.map((word, index) => add('text', { x, y: rowY(index) + 6, 'text-anchor': anchor }, word));
    const from = column(LEFT, 'end');
    const to = column(RIGHT, 'start');

    let active = 4;
    const show = (index) => {
      active = index;
      const strongest = [...LOOKS_AT[index]].sort((a, b) => b[1] - a[1])[0][0];
      lines.forEach((line) => {
        const on = line.from === index;
        line.path.classList.toggle('on', on);
        line.path.style.opacity = on ? 0.25 + line.weight * 0.8 : '';
        line.path.style.strokeWidth = on ? 1 + line.weight * 4 : '';
      });
      from.forEach((element, i) => element.classList.toggle('on', i === index));
      to.forEach((element, i) => element.classList.toggle('strong', LOOKS_AT[index].some(([target]) => target === i)));
      const [a, b] = [document.createElement('b'), document.createElement('b')];
      a.textContent = WORDS[index];
      b.textContent = WORDS[strongest];
      note.replaceChildren(a, ' looks mostly at ', b);
    };

    show(active);
    card.addEventListener('pointermove', (event) => {
      const box = svg.getBoundingClientRect();
      const scale = Math.min(box.width / 420, box.height / 430);
      const top = box.top + (box.height - 430 * scale) / 2;
      const index = Math.round(((event.clientY - top) / scale - 24) / 47);
      if (index !== active && WORDS[index]) show(index);
    });
    runWhileIdle(card, 1800, () => show((active + 1) % WORDS.length));
  }

  // ---------- Programming: types the same small program in each language ----------
  function initEditor(card) {
    // {k:...} is a keyword and {s:...} is quiet text such as strings.
    const PROGRAMS = {
      Python: '{k:def} greet(name):\n    {k:return} {s:f"Hi, {name}!"}\n\ngreet({s:"recruiter"})',
      JavaScript: '{k:const} greet = (name) =>\n  {s:`Hi, ${name}!`};\n\ngreet({s:"recruiter"});',
      C: '{k:void} greet({k:char} *name) {\n  printf({s:"Hi, %s!"}, name);\n}\n\ngreet({s:"recruiter"});',
      SQL: '{k:SELECT} {s:\'Hi, \'} || name || {s:\'!\'}\n{k:FROM} visitors\n{k:WHERE} role = {s:\'recruiter\'};',
      'HTML/CSS': '<{k:p} class={s:"greeting"}>\n  Hi, <{k:b}>recruiter</{k:b}>!\n</{k:p}>'
    };
    const names = Object.keys(PROGRAMS);
    const tabs = card.querySelector('.editor-tabs');
    const code = card.querySelector('code');
    const strings = /\{([ks]):((?:[^{}]|\{[^{}]*\})*)\}/g;
    let current = -1;
    let timer = null;

    const parse = (source) => {
      const parts = [];
      let last = 0;
      for (const match of source.matchAll(strings)) {
        parts.push(['', source.slice(last, match.index)], [match[1], match[2]]);
        last = match.index + match[0].length;
      }
      return [...parts, ['', source.slice(last)]];
    };
    const render = (parts, length) => {
      let left = length;
      code.replaceChildren(...parts.map(([style, content]) => {
        const span = document.createElement('span');
        span.className = style;
        span.textContent = content.slice(0, Math.max(left, 0));
        left -= content.length;
        return span;
      }));
    };

    const show = (index) => {
      if (index === current) return;
      current = index;
      buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(i === index)));
      const parts = parse(PROGRAMS[names[index]]);
      const total = parts.reduce((sum, [, content]) => sum + content.length, 0);
      clearInterval(timer);
      if (reduceMotion) {
        render(parts, total);
        return;
      }
      let typed = 0;
      timer = setInterval(() => {
        typed += 2;
        render(parts, typed);
        if (typed >= total) clearInterval(timer);
      }, 24);
    };

    const buttons = names.map((name, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = name;
      button.addEventListener('click', () => show(index));
      button.addEventListener('pointerenter', (event) => {
        if (event.pointerType === 'mouse') show(index);
      });
      return button;
    });
    tabs.append(...buttons);
    show(0);
    runWhileIdle(card, 3600, () => show((current + 1) % names.length));
  }

  // ---------- Frameworks: pointing at a window opens it, by sliding the ones in front down ----------
  function initDrawer(card) {
    const windows = [...card.querySelectorAll('.drawer-window')];
    let open = 2;
    const show = (index) => {
      open = index;
      windows.forEach((element, i) => element.classList.toggle('open', i === index));
    };
    windows.forEach((element, index) => {
      element.addEventListener('pointerenter', () => show(index));
      element.addEventListener('click', () => show(index));
    });
    show(open);
    runWhileIdle(card, 1700, () => show((open + 1) % windows.length));
  }

  // ---------- DevOps: runs once on arrival, then again from the button ----------
  function initPipeline(card) {
    const steps = [...card.querySelectorAll('.pipeline li')];
    const button = card.querySelector('.pipeline-run');
    const label = button.querySelector('span');
    const DURATIONS = [500, 1100, 1300, 900];
    const wait = (time) => new Promise((resolve) => { setTimeout(resolve, time); });

    const run = async () => {
      if (button.disabled) return;
      button.disabled = true;
      label.textContent = 'Shipping…';
      steps.forEach((step) => step.classList.remove('running', 'done'));
      for (const [index, step] of steps.entries()) {
        step.classList.add('running');
        await wait(DURATIONS[index]);
        step.classList.replace('running', 'done');
      }
      label.textContent = 'Ship it again';
      button.disabled = false;
    };

    if (reduceMotion) {
      steps.forEach((step) => step.classList.add('done'));
      button.hidden = true;
      return;
    }
    button.addEventListener('click', run);
    const arrival = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      arrival.disconnect();
      run();
    }, { threshold: 0.6 });
    arrival.observe(card);
  }
});
