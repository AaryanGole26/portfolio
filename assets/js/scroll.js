// Ties two sections to the scroll position (styles in scroll.css). The page itself scrolls normally.
document.addEventListener('DOMContentLoaded', () => {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

  const clamp = (value) => Math.min(Math.max(value, 0), 1);

  // ---------- About: words light up in reading order ----------
  const about = document.getElementById('about');
  const frame = about.querySelector('.about-frame');
  const text = about.querySelector('.lit-text');
  const FADE_WORDS = 5; // how many words are part way lit at once
  const DIM = 0.16;

  const splitWords = (node) => {
    [...node.childNodes].forEach((child) => {
      if (child.nodeType === Node.ELEMENT_NODE) {
        splitWords(child);
        return;
      }
      const pieces = child.textContent.split(/(\s+)/).filter(Boolean).map((piece) => {
        if (!piece.trim()) return ' ';
        const word = document.createElement('span');
        word.className = 'word';
        word.textContent = piece;
        return word;
      });
      child.replaceWith(...pieces);
    });
  };
  splitWords(text);
  const words = [...text.querySelectorAll('.word')].map((element) => ({
    element,
    underlined: element.closest('.highlight-scroll'),
    lit: -1
  }));

  const pinIfItFits = () => {
    about.classList.remove('is-pinned');
    const content = frame.querySelector('.section-content');
    about.classList.toggle('is-pinned', content.offsetHeight < window.innerHeight - 150);
  };

  const lightWords = (height) => {
    const box = about.getBoundingClientRect();
    if (box.bottom < 0 || box.top > height) return;
    // Starts while the section is still arriving, so nobody lands on a dark page, and ends before it leaves.
    const start = height * 0.55;
    const end = about.classList.contains('is-pinned') ? height * 1.25 - box.height : height * 0.6 - box.height;
    const position = clamp((start - box.top) / (start - end)) * (words.length + FADE_WORDS);

    words.forEach((word, index) => {
      const lit = clamp((position - index) / FADE_WORDS);
      if (lit === word.lit) return;
      word.lit = lit;
      word.element.style.opacity = DIM + (1 - DIM) * lit;
      word.underlined?.style.setProperty('--lit', lit);
    });
  };

  // ---------- Systems: cards rise tilted and straighten as they reach the middle ----------
  const cards = [...document.querySelectorAll('.system-card')];
  const tiltCards = (height) => {
    const maxTilt = window.innerWidth < 900 ? 4 : 11;
    const boxes = cards.map((card) => card.getBoundingClientRect());
    cards.forEach((card, index) => {
      const box = boxes[index];
      if (box.bottom < -200 || box.top > height + 200) return;
      // -1 above the screen, 0 in the middle, 1 below. The middle fifth counts as straight, for reading.
      const offset = ((box.top + box.height / 2) / height - 0.5) * 2;
      const away = Math.sign(offset) * clamp((Math.abs(offset) - 0.2) / 0.9);
      const side = index % 2 ? -1 : 1;
      card.style.setProperty('--tilt', `${(away * side * maxTilt).toFixed(2)}deg`);
      card.style.setProperty('--size', (1 - Math.abs(away) * 0.1).toFixed(3));
      card.style.setProperty('--glow', (1 - Math.abs(away) * 0.75).toFixed(3));
    });
  };

  let queued = false;
  const update = () => {
    queued = false;
    const height = window.innerHeight;
    lightWords(height);
    tiltCards(height);
  };
  const queue = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(update);
  };

  let width = 0;
  const resize = () => {
    // Phones change height as the address bar hides; only a new width can change the layout.
    if (window.innerWidth !== width) {
      width = window.innerWidth;
      pinIfItFits();
    }
    queue();
  };
  window.addEventListener('scroll', queue, { passive: true });
  window.addEventListener('resize', resize);
  document.fonts?.ready.then(() => {
    pinIfItFits();
    queue();
  });
  resize();
});
