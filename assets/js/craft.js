// Three small transitions (styles in craft.css): the theme spreads like ink, digits roll like
// an odometer, and headings decode from code symbols. All of them stay off when the visitor's
// device asks for reduced motion, and the page works the same without them.
(() => {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  const clamp = (value) => Math.min(Math.max(value, 0), 1);

  // ---------- Theme: the new colours spread from the switch like ink ----------
  const INK_MS = 950;
  const INK_FRAMES = 16;
  const INK_POINTS = 72;
  const INK_DROPS = 16;

  // Every frame has the same number of points and drops, so the browser can blend one into the next.
  function inkFrames(x, y) {
    const reach = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    const waves = [3, 5, 8, 13].map((lobes) => ({ lobes, phase: Math.random() * Math.PI * 2, drift: Math.random() * 2 - 1 }));
    const drops = Array.from({ length: INK_DROPS }, (_, index) => ({
      angle: ((index + Math.random() * 0.8) / INK_DROPS) * Math.PI * 2,
      ahead: 1.1 + Math.random() * 0.16,
      size: 0.014 + Math.random() * 0.03
    }));
    const at = (angle, radius) => [x + Math.cos(angle) * radius, y + Math.sin(angle) * radius];
    const write = ([px, py]) => `${px.toFixed(1)} ${py.toFixed(1)}`;

    return Array.from({ length: INK_FRAMES + 1 }, (_, frame) => {
      const time = frame / INK_FRAMES;
      const eased = time < 0.5 ? 2 * time * time : 1 - 2 * (1 - time) ** 2;
      const front = reach * 1.3 * eased;
      // The edge is most ragged half way and never falls short of the corners at the end.
      const ragged = Math.sin(Math.PI * Math.min(time * 1.1, 1)) * 0.3 + 0.06;
      const edge = Array.from({ length: INK_POINTS }, (__, index) => {
        const angle = (index / INK_POINTS) * Math.PI * 2;
        const wobble = waves.reduce((sum, { lobes, phase, drift }, order) => (
          sum + Math.sin(angle * lobes + phase + drift * time * 3) * [0.22, 0.26, 0.3, 0.22][order]
        ), 0);
        return at(angle, front * (1 + wobble * ragged));
      });
      const middle = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const outline = edge.map((point, index) => (
        `Q${write(point)} ${write(middle(point, edge[(index + 1) % INK_POINTS]))}`
      )).join('');
      const splashes = drops.map(({ angle, ahead, size }) => {
        const [cx, cy] = at(angle, front * ahead);
        const r = reach * size * Math.sin(Math.PI * clamp(time * 1.15));
        return `M${write([cx - r, cy])}A${r.toFixed(1)} ${r.toFixed(1)} 0 1 1 ${write([cx + r, cy])}A${r.toFixed(1)} ${r.toFixed(1)} 0 1 1 ${write([cx - r, cy])}Z`;
      }).join('');
      return `path("M${write(middle(edge[INK_POINTS - 1], edge[0]))}${outline}Z${splashes}")`;
    });
  }

  function inkWipe(source, applyTheme) {
    if (!document.startViewTransition || calm.matches || document.hidden) {
      applyTheme();
      return;
    }
    const root = document.documentElement;
    const box = source.getBoundingClientRect();
    const transition = document.startViewTransition(() => {
      // Colours change at once here: the ink does the fading.
      root.classList.add('theme-inking');
      applyTheme();
    });
    transition.ready.then(() => {
      root.animate(
        { clipPath: inkFrames(box.left + box.width / 2, box.top + box.height / 2) },
        { duration: INK_MS, easing: 'linear', fill: 'both', pseudoElement: '::view-transition-new(root)' }
      );
    }).catch(() => { /* A second click replaces the first wipe. */ });
    transition.finished.finally(() => root.classList.remove('theme-inking'));
  }

  // ---------- Numbers: each digit rolls into place ----------
  const ROLL_MS = 550;
  const SPIN_MS = 1100;
  const SPIN_STAGGER_MS = 90;

  // A digit keeps its real text for its size and for screen readers. A strip of 0-9, three times over, rolls on top.
  function digitCell(digit, position) {
    const cell = document.createElement('span');
    cell.className = 'roll-digit';
    const real = document.createElement('span');
    real.textContent = digit;
    cell.append(real);
    cell.style.setProperty('--at', position);
    return cell;
  }

  const rolling = new Map();

  function settle(host) {
    const state = rolling.get(host);
    if (!state) return;
    clearTimeout(state.timer);
    rolling.delete(host);
    host.textContent = state.text;
  }

  // Changes the text of an element, rolling the digits that differ.
  function rollTo(host, text) {
    const state = rolling.get(host);
    const before = state ? state.text : host.textContent;
    if (before === text) return;
    if (calm.matches || document.hidden || !/\d/.test(before)) {
      settle(host);
      host.textContent = text;
      return;
    }

    // Digits line up from the right inside each number, so 9 to 10 rolls the 9 and adds a 1.
    const numbers = (value) => value.match(/\d+/g) || [];
    const old = state ? state.numbers : numbers(before).map((number) => [...number].map((digit) => ({ digit: Number(digit), at: 10 + Number(digit) })));
    const cells = [];
    const next = [];
    const wrapper = document.createElement('span');
    wrapper.className = 'roll';
    let order = 0;
    text.split(/(\d+)/).forEach((part) => {
      if (!/^\d/.test(part)) {
        wrapper.append(part);
        return;
      }
      const from = old[order] || [];
      order += 1;
      next.push([...part].map((char, index) => {
        const digit = Number(char);
        const last = from[from.length - part.length + index];
        const start = last ? last.at : 10 + digit - 3;
        // The short way round: 9 to 0 is one step up.
        const step = last ? ((digit - last.digit + 14) % 10) - 4 : 3;
        const target = start + step;
        const at = target < 0 || target > 29 ? 10 + digit : target;
        const cell = digitCell(char, start);
        wrapper.append(cell);
        cells.push([cell, at]);
        return { digit, at };
      }));
    });
    host.replaceChildren(wrapper);
    wrapper.getBoundingClientRect(); // The strips must be in place before they start to move.
    cells.forEach(([cell, at]) => cell.style.setProperty('--at', at));
    clearTimeout(state?.timer);
    rolling.set(host, { text, numbers: next, timer: setTimeout(() => settle(host), ROLL_MS + 80) });
  }

  // Stats wait at zero as they come into view, then spin up to their value.
  function primeNumber(host) {
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    let node = walker.nextNode();
    while (node && !/\d/.test(node.data)) node = walker.nextNode();
    if (!node) return () => {};

    const wrapper = document.createElement('span');
    wrapper.className = 'roll';
    const cells = [];
    node.data.trim().split(/(\d)/).forEach((part) => {
      if (!/\d/.test(part)) {
        wrapper.append(part);
        return;
      }
      const cell = digitCell(part, 0);
      cells.push(cell);
      wrapper.append(cell);
    });
    node.replaceWith(wrapper);
    return () => {
      cells.forEach((cell, index) => {
        cell.style.setProperty('--roll-time', `${SPIN_MS + index * SPIN_STAGGER_MS}ms`);
        cell.style.setProperty('--at', 10 + Number(cell.textContent));
      });
      setTimeout(() => wrapper.replaceWith(node), SPIN_MS + cells.length * SPIN_STAGGER_MS + 80);
    };
  }

  // ---------- Headings: code symbols settle into letters ----------
  const SYMBOLS = '<>/{}[]()=+*#$%&;:01_~';
  const symbol = () => SYMBOLS[Math.floor(Math.random() * SYMBOLS.length)];
  const SHUFFLE_MS = 55;

  // The real letters stay in place, unseen, so nothing on the page moves while the symbols change.
  function primeHeading(host, pace = 1) {
    const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) if (walker.currentNode.data.trim()) nodes.push(walker.currentNode);
    const letters = [];
    const swaps = nodes.map((node) => {
      const wrapper = document.createElement('span');
      node.data.split(/(\s+)/).forEach((part) => {
        if (!part.trim()) {
          wrapper.append(part);
          return;
        }
        [...part].forEach((char) => {
          const letter = document.createElement('span');
          letter.className = 'code-letter';
          letter.dataset.symbol = symbol();
          letter.textContent = char;
          letters.push(letter);
          wrapper.append(letter);
        });
      });
      node.replaceWith(wrapper);
      return { node, wrapper };
    });

    return () => {
      const gap = Math.min(55, 750 / letters.length) * pace;
      const start = performance.now() + 160;
      let shuffled = 0;
      let done = 0;
      const step = (now) => {
        while (done < letters.length && now >= start + done * gap) {
          letters[done].className = '';
          done += 1;
        }
        if (now - shuffled > SHUFFLE_MS) {
          shuffled = now;
          for (let index = done; index < letters.length; index += 1) letters[index].dataset.symbol = symbol();
          letters.slice(done, done + 2).forEach((letter) => letter.classList.add('next'));
        }
        if (done < letters.length) requestAnimationFrame(step);
        else swaps.forEach(({ node, wrapper }) => wrapper.replaceWith(node));
      };
      requestAnimationFrame(step);
    };
  }

  // Gets an element ready as it enters the screen, and plays it once it is properly in view.
  function playOnce(elements, prime) {
    const ready = new Map();
    const play = new IntersectionObserver((entries) => {
      entries.forEach(({ isIntersecting, target }) => {
        if (!isIntersecting) return;
        play.unobserve(target);
        ready.get(target)();
      });
    }, { rootMargin: '0px 0px -14% 0px' });
    const enter = new IntersectionObserver((entries) => {
      entries.forEach(({ isIntersecting, target }) => {
        if (!isIntersecting) return;
        enter.unobserve(target);
        ready.set(target, prime(target));
        play.observe(target);
      });
    });
    elements.forEach((element) => enter.observe(element));
  }

  window.craft = { inkWipe, rollTo };

  document.addEventListener('DOMContentLoaded', () => {
    if (calm.matches) return;
    const name = document.querySelector('.hero-text h1');
    const showName = primeHeading(name, 1.6);
    document.addEventListener('page-shown', () => setTimeout(showName, 450), { once: true });

    playOnce(document.querySelectorAll('main h2, section h2'), (heading) => primeHeading(heading));
    playOnce([...document.querySelectorAll('.metric-badge, .num')].filter((element) => /\d/.test(element.textContent)), primeNumber);
  });
})();
