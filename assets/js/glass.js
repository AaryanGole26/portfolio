// Liquid glass: bends whatever is behind an element around its rim, the way a thick lens does.
// CSS draws the blur, tint and highlights for every browser (see .liquid in features.css).
// Only Chromium can bend a backdrop with an SVG filter, so this adds that part there and does nothing elsewhere.
document.addEventListener('DOMContentLoaded', () => {
  // The highlight on each rim turns towards the pointer. On touch screens it stays still, to keep scrolling smooth.
  const pieces = [...document.querySelectorAll('.liquid')];
  let queued = false;
  let light = null;
  const turnLight = () => {
    queued = false;
    // Measured together first: measuring between changes would redo the page's styles for every piece.
    const boxes = pieces.map((piece) => piece.getBoundingClientRect());
    pieces.forEach((piece, index) => {
      const box = boxes[index];
      if (!box.width || box.bottom < -100 || box.top > window.innerHeight + 100) return;
      const angle = Math.atan2(light.y - box.top - box.height / 2, light.x - box.left - box.width / 2) * (180 / Math.PI) - 90;
      piece.style.setProperty('--light', `${angle.toFixed(1)}deg`);
    });
  };
  const queueLight = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(turnLight);
  };
  if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    window.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'mouse') return;
      light = { x: event.clientX, y: event.clientY };
      queueLight();
    }, { passive: true });
  }

  const chromium = navigator.userAgentData?.brands.some(({ brand }) => brand === 'Chromium');
  const wantsSolid = window.matchMedia('(prefers-reduced-transparency: reduce)').matches;
  // Bending the backdrop again on every scrolled frame is too much work for most phones. They keep the plain frosted glass.
  const touch = window.matchMedia('(hover: none), (pointer: coarse)').matches;
  if (!chromium || wantsSolid || touch) return;

  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', '0');
  svg.setAttribute('height', '0');
  svg.setAttribute('aria-hidden', 'true');
  svg.style.position = 'absolute';
  document.body.append(svg);

  // Red and green hold how far each pixel is pushed sideways and down; 128 means not at all.
  function lensMap(width, height, radius, rim) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d');
    const image = context.createImageData(width, height);
    const [halfW, halfH] = [width / 2, height / 2];
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const [dx, dy] = [x + 0.5 - halfW, y + 0.5 - halfH];
        const qx = Math.abs(dx) - halfW + radius;
        const qy = Math.abs(dy) - halfH + radius;
        const corner = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
        const inside = radius - corner - Math.min(Math.max(qx, qy), 0);
        let [nx, ny] = [0, 0];
        if (qx > 0 && qy > 0) [nx, ny] = [qx / corner, qy / corner];
        else if (qx > qy) nx = 1;
        else ny = 1;
        const bend = inside < rim ? (1 - Math.max(0, inside) / rim) ** 2.2 : 0;
        const at = (y * width + x) * 4;
        image.data[at] = 128 - 127 * nx * Math.sign(dx) * bend;
        image.data[at + 1] = 128 - 127 * ny * Math.sign(dy) * bend;
        image.data[at + 2] = 128;
        image.data[at + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
    return canvas.toDataURL();
  }

  const make = (name, attributes) => {
    const element = document.createElementNS(NS, name);
    Object.entries(attributes).forEach(([key, value]) => element.setAttribute(key, value));
    return element;
  };

  document.querySelectorAll('.liquid').forEach((element, index) => {
    const id = `lens-${index}`;
    const filter = make('filter', { id, x: 0, y: 0, filterUnits: 'userSpaceOnUse', primitiveUnits: 'userSpaceOnUse', 'color-interpolation-filters': 'sRGB' });
    svg.append(filter);
    // Glass with text on it needs more frost, or the text behind shows through.
    const frost = element.dataset.frost || 1.6;
    let size = '';

    const update = () => {
      const [width, height] = [element.offsetWidth, element.offsetHeight];
      if (!width || !height || size === `${width}x${height}`) return;
      size = `${width}x${height}`;
      const radius = Math.min(parseFloat(getComputedStyle(element).borderTopLeftRadius) || 0, width / 2, height / 2);
      const rim = Math.min(26, height / 2, width / 2);
      const map = make('feImage', { x: 0, y: 0, width, height, result: 'map', preserveAspectRatio: 'none' });
      map.setAttribute('href', lensMap(width, height, radius, rim));
      filter.setAttribute('width', width);
      filter.setAttribute('height', height);
      filter.replaceChildren(
        make('feGaussianBlur', { in: 'SourceGraphic', stdDeviation: frost, result: 'soft' }),
        map,
        make('feDisplacementMap', { in: 'soft', in2: 'map', scale: Math.round(rim * 2.8), xChannelSelector: 'R', yChannelSelector: 'G' })
      );
      element.style.setProperty('--lens', `url(#${id})`);
      element.classList.add('has-lens');
    };

    // Resizing (or a card appearing) redraws the lens once it settles.
    let timer = null;
    new ResizeObserver(() => {
      clearTimeout(timer);
      timer = setTimeout(update, 120);
    }).observe(element);
  });
});
