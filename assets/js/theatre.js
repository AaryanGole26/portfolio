// Theatre view (styles in theatre.css): a demo video opens in front of the page with the project's
// details beside it, or below it on a phone held upright.
// Nothing is built or loaded until the first demo is opened.
(() => {
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  const GROW = { duration: 460, easing: 'cubic-bezier(0.2, 0.9, 0.25, 1)' };
  const SHRINK = { duration: 280, easing: 'cubic-bezier(0.4, 0, 0.2, 1)' };

  let dialog = null;
  let stage = null;
  let details = null;
  let showing = null; // { container, picture }: the video on show, and the picture that holds its place in the card.

  function build() {
    dialog = document.createElement('dialog');
    dialog.className = 'theatre';
    dialog.autofocus = true;
    const panel = document.createElement('div');
    panel.className = 'theatre-panel';
    stage = document.createElement('div');
    stage.className = 'theatre-stage';
    details = document.createElement('div');
    details.className = 'theatre-details current';
    const close = document.createElement('button');
    close.type = 'button';
    close.className = 'theatre-close';
    close.setAttribute('aria-label', 'Close');
    close.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg>';
    panel.append(stage, details);
    dialog.append(panel, close);
    document.body.append(dialog);

    close.addEventListener('click', hide);
    dialog.addEventListener('click', (event) => {
      if (event.target === dialog) hide();
    });
    dialog.addEventListener('cancel', (event) => {
      event.preventDefault();
      hide();
    });
    dialog.addEventListener('keydown', (event) => {
      if (event.target !== dialog || (event.key !== ' ' && event.key !== 'k')) return;
      event.preventDefault();
      const video = stage.querySelector('video');
      if (video.paused) video.play().catch(() => {});
      else video.pause();
    });
    // Browsers may close a dialog themselves on a second Escape.
    dialog.addEventListener('close', putBack);
  }

  // The project's own text, without the parts that only make sense inside the card.
  function copyDetails(card) {
    const copy = card.querySelector('.info-content').cloneNode(true);
    copy.querySelectorAll('.roll').forEach((number) => number.replaceWith(number.textContent));
    const title = copy.querySelector('h3');
    title.id = 'theatreTitle';
    dialog.setAttribute('aria-labelledby', title.id);
    const actions = copy.querySelector('.showcase-actions');
    details.replaceChildren(copy);
    if (actions) details.append(actions);
    copy.scrollTop = 0;
  }

  // Moves the stage from the card's place to its own, so the video seems to step forward.
  const between = (from) => {
    const to = stage.getBoundingClientRect();
    return `translate(${from.left + from.width / 2 - to.left - to.width / 2}px, ${from.top + from.height / 2 - to.top - to.height / 2}px) scale(${from.width / to.width})`;
  };

  function open(container) {
    if (showing) return;
    if (!dialog) build();
    const card = container.closest('.project-showcase');
    const from = container.getBoundingClientRect();
    const picture = container.querySelector('.showcase-img').cloneNode();
    showing = { container, picture };
    copyDetails(card);
    container.replaceWith(picture);
    stage.append(container);
    document.documentElement.classList.add('theatre-open');
    dialog.classList.remove('leaving');
    dialog.showModal();
    if (!calm.matches) stage.animate([{ transform: between(from) }, { transform: 'none' }], GROW);
  }

  function hide() {
    if (!showing || dialog.classList.contains('leaving')) return;
    showing.container.querySelector('video').pause();
    if (calm.matches) {
      dialog.close();
      return;
    }
    dialog.classList.add('leaving');
    const to = showing.picture.getBoundingClientRect();
    const finish = () => dialog.close();
    stage.animate([{ transform: 'none' }, { transform: between(to) }], { ...SHRINK, fill: 'forwards' }).finished.then((shrink) => {
      finish();
      shrink.cancel();
    }, finish);
  }

  function putBack() {
    if (!showing) return;
    const { container, picture } = showing;
    showing = null;
    container.querySelector('video').pause();
    container.classList.remove('playing', 'buffering', 'controls-idle');
    picture.replaceWith(container);
    document.documentElement.classList.remove('theatre-open');
    container.querySelector('.play-overlay-v2').focus({ preventScroll: true });
  }

  window.theatre = { open };
})();
