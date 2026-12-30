document.addEventListener('DOMContentLoaded', () => {
  const CONTACT_EMAIL = 'goleaaryan7@gmail.com';
  const CONTACT_TIMEOUT_MS = 15000;
  const CHAT_TIMEOUT_MS = 12000;
  const STACKED_LAYOUT = window.matchMedia('(min-width: 1025px), (min-width: 821px) and (min-height: 501px)');

  const TAB_BAR = window.matchMedia('(max-width: 740px)');

  const nav = document.querySelector('.global-nav');
  const isStackedLayout = () => STACKED_LAYOUT.matches;

  // Only reachable during local testing: the deployed site is never opened as a file.
  const OPENED_AS_FILE = window.location.protocol === 'file:';
  const OPENED_AS_FILE_MESSAGE = 'This page was opened as a file, so it can\'t reach the server. Run "npm run dev" and open http://localhost:8888 instead.';

  initFadeIn();
  initSmoothAnchors();
  initTheme();
  initPreloader();
  initToastAndCopy();
  initNavbar();
  initScrollSpy();
  initTabBar();
  initScrollProgress();
  initPointerEffects();
  const videos = initVideos();
  const projects = initProjects(videos);
  initTrace();
  initContactForm();
  initChatbot();
  initCursor();
  initClock();
  initChatDock();
  initReveal();
  initResting();

  function initFadeIn() {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion) return;

    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.style.opacity = '1';
        entry.target.style.transform = 'translateY(0)';
        observer.unobserve(entry.target);
      });
    }, { rootMargin: '0px 0px -60px 0px', threshold: 0.05 });

    document.querySelectorAll('.section-content, .certifications').forEach((element) => {
      element.style.opacity = '0';
      element.style.transform = 'translateY(30px)';
      element.style.transition = 'opacity 0.6s ease-out, transform 0.6s ease-out';
      observer.observe(element);
    });
  }

  function initSmoothAnchors() {
    document.querySelectorAll('a[href^="#"]').forEach((anchor) => {
      anchor.addEventListener('click', (event) => {
        const target = document.querySelector(anchor.getAttribute('href'));
        if (!target) return;
        event.preventDefault();
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    });
  }

  function initTheme() {
    const toggle = document.getElementById('themeToggle');

    // The switch starts in the saved theme without animating into it.
    document.body.classList.add('theme-init');
    toggle.checked = !document.body.classList.contains('light-mode');
    requestAnimationFrame(() => requestAnimationFrame(() => document.body.classList.remove('theme-init')));

    // The browser bar on iPhone and Android takes the page colour.
    const themeColor = document.getElementById('themeColor');
    const syncThemeColor = () => {
      themeColor.content = document.body.classList.contains('light-mode') ? '#ffffff' : '#000000';
    };
    syncThemeColor();

    toggle.addEventListener('change', () => {
      window.craft.inkWipe(toggle.parentElement, () => {
        document.body.classList.toggle('light-mode', !toggle.checked);
        syncThemeColor();
      });
      try {
        localStorage.setItem('theme', toggle.checked ? 'dark' : 'light');
      } catch {
        // The choice still applies to this visit when storage is blocked.
      }
    });
  }

  function initPreloader() {
    const preloader = document.querySelector('.preloader');
    const hide = () => {
      preloader.classList.add('done');
      document.dispatchEvent(new CustomEvent('page-shown'));
    };
    window.addEventListener('load', hide, { once: true });
    // Slow fonts or icons from a CDN should never hold the page back.
    setTimeout(hide, 1500);
  }

  function initToastAndCopy() {
    const toast = document.getElementById('toast');
    let timer = null;
    const show = (text) => {
      toast.textContent = text;
      toast.hidden = false;
      requestAnimationFrame(() => toast.classList.add('visible'));
      clearTimeout(timer);
      timer = setTimeout(() => toast.classList.remove('visible'), 2600);
    };

    document.querySelectorAll('[data-copy]').forEach((button) => {
      button.addEventListener('click', async () => {
        const value = button.dataset.copy;
        try {
          await navigator.clipboard.writeText(value);
          show(`Discord username copied: ${value}`);
        } catch {
          show(`Discord: ${value}`);
        }
      });
    });
  }

  function initNavbar() {
    const logo = document.querySelector('.logo');
    const projectsSection = document.getElementById('projects');
    let projectsInView = false;

    const syncScrollState = () => {
      logo.classList.toggle('compact', window.scrollY > 50);
      nav.classList.toggle('scrolled', window.scrollY > 20);
    };

    // The stacked project cards fill the screen, so the navbar steps aside for them.
    const syncVisibility = () => {
      const hidden = projectsInView && isStackedLayout();
      nav.classList.toggle('away', hidden);
    };

    new IntersectionObserver(([entry]) => {
      projectsInView = entry.isIntersecting;
      syncVisibility();
    }, { rootMargin: '-1px 0px -99% 0px' }).observe(projectsSection);

    window.addEventListener('scroll', syncScrollState, { passive: true });
    window.addEventListener('resize', syncVisibility);
    syncScrollState();
  }

  function initScrollSpy() {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const container = document.querySelector('.nav-links');
    const links = [...document.querySelectorAll('.nav-item')];
    const indicator = document.createElement('span');
    indicator.className = 'nav-indicator';
    indicator.setAttribute('aria-hidden', 'true');
    const lens = document.createElement('i');
    indicator.append(lens);
    container.prepend(indicator);

    // The indicator slides to a hovered link, then back to the current section.
    let target = null;
    const moveIndicator = (wanted) => {
      // The tab bar leaves out Focus, so About stands in for it.
      const link = wanted?.hash === '#systems' && !wanted.offsetWidth ? links.find(({ hash }) => hash === '#about') : wanted;
      links.forEach((item) => item.classList.toggle('lit', item === link));
      if (link !== target && target && !reduceMotion) {
        // Swells like a drop of water while it travels.
        lens.animate([{ transform: 'none' }, { transform: 'scale(1.1, 1.24)', offset: 0.4 }, { transform: 'none' }], { duration: 520, easing: 'ease-out' });
      }
      target = link;
      if (!link?.offsetWidth) {
        indicator.style.opacity = '0';
        return;
      }
      indicator.style.width = `${link.offsetWidth}px`;
      indicator.style.transform = `translate(${link.offsetLeft}px, ${link.offsetTop + link.offsetHeight / 2}px) translateY(-50%)`;
      indicator.style.opacity = '1';
    };
    const activeLink = () => links.find((link) => link.classList.contains('nav-active'));

    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        links.forEach((link) => {
          link.classList.toggle('nav-active', link.getAttribute('href') === `#${entry.target.id}`);
        });
        moveIndicator(activeLink());
      });
    }, { rootMargin: '-20% 0px -60% 0px', threshold: 0 });

    document.querySelectorAll('section[id]').forEach((section) => observer.observe(section));
    links.forEach((link) => link.addEventListener('mouseenter', () => moveIndicator(link)));
    container.addEventListener('mouseleave', () => moveIndicator(activeLink()));
    window.addEventListener('resize', () => moveIndicator(activeLink()));
    document.fonts?.ready.then(() => moveIndicator(activeLink()));
  }

  // On phones the tab bar shrinks while reading down the page, and grows back on the way up.
  function initTabBar() {
    let lastY = window.scrollY;
    window.addEventListener('scroll', () => {
      const y = window.scrollY;
      if (Math.abs(y - lastY) < 8) return;
      document.body.classList.toggle('tabs-small', y > lastY && y > 200);
      lastY = y;
    }, { passive: true });
  }

  function initScrollProgress() {
    const bar = document.querySelector('.scroll-progress');
    let frame = null;
    const update = () => {
      frame = null;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      bar.style.transform = `scaleX(${max > 0 ? Math.min(1, window.scrollY / max) : 0})`;
    };
    window.addEventListener('scroll', () => {
      if (!frame) frame = requestAnimationFrame(update);
    }, { passive: true });
    update();
  }

  // Pointer effects: card spotlights, the hero grid glow, and the photo tilt.
  function initPointerEffects() {
    const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (!finePointer) return;

    const SPOTLIGHT = '.system-card, .stack-card, .certifications, .contact-form';
    document.addEventListener('pointermove', (event) => {
      const card = event.target.closest?.(SPOTLIGHT);
      if (!card) return;
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--mx', `${event.clientX - rect.left}px`);
      card.style.setProperty('--my', `${event.clientY - rect.top}px`);
    }, { passive: true });

    const hero = document.querySelector('.hero');
    const photo = document.querySelector('.hero-pic .image-clip');
    hero.addEventListener('pointermove', (event) => {
      const rect = hero.getBoundingClientRect();
      hero.style.setProperty('--hx', `${event.clientX - rect.left}px`);
      hero.style.setProperty('--hy', `${event.clientY - rect.top}px`);
      hero.classList.add('pointer-active');
      if (reduceMotion || !photo) return;
      const box = photo.getBoundingClientRect();
      const x = (event.clientX - (box.left + box.width / 2)) / rect.width;
      const y = (event.clientY - (box.top + box.height / 2)) / rect.height;
      photo.style.setProperty('--tilt-y', `${(x * 10).toFixed(2)}deg`);
      photo.style.setProperty('--tilt-x', `${(-y * 10).toFixed(2)}deg`);
    }, { passive: true });
    hero.addEventListener('pointerleave', () => {
      hero.classList.remove('pointer-active');
      photo?.style.setProperty('--tilt-x', '0deg');
      photo?.style.setProperty('--tilt-y', '0deg');
    });
  }

  function initVideos() {
    const containers = [...document.querySelectorAll('.video-container[data-video]')];
    const IDLE_MS = 2500;
    const SEEK_STEP = 5;

    const formatTime = (seconds) => {
      if (!Number.isFinite(seconds)) return '0:00';
      const minutes = Math.floor(seconds / 60);
      return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
    };

    const pauseAll = (except) => {
      containers.forEach((container) => {
        if (container === except) return;
        const video = container.querySelector('video');
        if (!video.paused) video.pause();
      });
    };

    const setIcon = (button, icon, label) => {
      button.querySelector('i').className = `bx ${icon}`;
      button.setAttribute('aria-label', label);
    };

    function buildControls(container, video) {
      const bar = document.createElement('div');
      bar.className = 'vp-controls';
      bar.innerHTML = `
        <button type="button" class="vp-btn vp-play" aria-label="Pause"><i class="bx bx-pause"></i></button>
        <div class="vp-progress" role="slider" tabindex="0" aria-label="Seek" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
          <div class="vp-track"><div class="vp-buffered"></div><div class="vp-fill"></div></div>
          <div class="vp-thumb"></div>
        </div>
        <span class="vp-time">0:00 / 0:00</span>
        <button type="button" class="vp-btn vp-mute" aria-label="Unmute"><i class="bx bx-volume-mute"></i></button>
        <button type="button" class="vp-btn vp-fs" aria-label="Full screen"><i class="bx bx-fullscreen"></i></button>`;
      container.append(bar);

      const playButton = bar.querySelector('.vp-play');
      const muteButton = bar.querySelector('.vp-mute');
      const fullscreenButton = bar.querySelector('.vp-fs');
      const progress = bar.querySelector('.vp-progress');
      const fill = bar.querySelector('.vp-fill');
      const buffered = bar.querySelector('.vp-buffered');
      const thumb = bar.querySelector('.vp-thumb');
      const time = bar.querySelector('.vp-time');
      let idleTimer = null;

      const togglePlay = () => (video.paused ? video.play().catch(() => {}) : video.pause());

      const wake = () => {
        container.classList.remove('controls-idle');
        clearTimeout(idleTimer);
        idleTimer = setTimeout(() => {
          if (!video.paused && !container.classList.contains('scrubbing')) container.classList.add('controls-idle');
        }, IDLE_MS);
      };

      const renderTime = () => {
        const ratio = video.duration ? video.currentTime / video.duration : 0;
        fill.style.width = `${ratio * 100}%`;
        thumb.style.left = `${ratio * 100}%`;
        time.textContent = `${formatTime(video.currentTime)} / ${formatTime(video.duration)}`;
        progress.setAttribute('aria-valuenow', String(Math.round(ratio * 100)));
        progress.setAttribute('aria-valuetext', time.textContent);
      };

      const renderBuffered = () => {
        if (!video.duration || !video.buffered.length) return;
        buffered.style.width = `${(video.buffered.end(video.buffered.length - 1) / video.duration) * 100}%`;
      };

      const seekTo = (clientX) => {
        if (!video.duration) return;
        const rect = progress.getBoundingClientRect();
        const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
        video.currentTime = ratio * video.duration;
        renderTime();
      };

      playButton.addEventListener('click', togglePlay);
      muteButton.addEventListener('click', () => {
        video.muted = !video.muted;
        if (!video.muted && video.volume === 0) video.volume = 1;
      });
      fullscreenButton.addEventListener('click', () => {
        if (document.fullscreenElement) {
          document.exitFullscreen();
        } else if (container.requestFullscreen) {
          container.requestFullscreen().catch(() => video.webkitEnterFullscreen?.());
        } else {
          // iPhone Safari can only make the video itself full screen.
          video.webkitEnterFullscreen?.();
        }
      });

      progress.addEventListener('pointerdown', (event) => {
        progress.setPointerCapture(event.pointerId);
        container.classList.add('scrubbing');
        seekTo(event.clientX);
      });
      progress.addEventListener('pointermove', (event) => {
        if (container.classList.contains('scrubbing')) seekTo(event.clientX);
      });
      const endScrub = () => {
        container.classList.remove('scrubbing');
        wake();
      };
      progress.addEventListener('pointerup', endScrub);
      progress.addEventListener('pointercancel', endScrub);
      progress.addEventListener('keydown', (event) => {
        const moves = { ArrowRight: SEEK_STEP, ArrowLeft: -SEEK_STEP };
        if (event.key in moves) video.currentTime = Math.max(0, video.currentTime + moves[event.key]);
        else if (event.key === 'Home') video.currentTime = 0;
        else if (event.key === 'End' && video.duration) video.currentTime = video.duration - 1;
        else if (event.key === ' ' || event.key === 'k') togglePlay();
        else return;
        event.preventDefault();
        wake();
      });

      // Mouse: a click on the video plays or pauses. Touch: a tap shows or hides the controls.
      video.addEventListener('pointerup', (event) => {
        if (event.pointerType === 'mouse') {
          togglePlay();
          wake();
        } else if (container.classList.contains('controls-idle')) {
          wake();
        } else if (!video.paused) {
          container.classList.add('controls-idle');
        }
      });
      container.addEventListener('pointermove', (event) => {
        if (event.pointerType === 'mouse') wake();
      });
      bar.addEventListener('pointerdown', wake);

      video.addEventListener('play', () => {
        setIcon(playButton, 'bx-pause', 'Pause');
        container.classList.remove('is-paused');
        wake();
      });
      video.addEventListener('pause', () => {
        setIcon(playButton, 'bx-play', 'Play');
        container.classList.add('is-paused');
        container.classList.remove('controls-idle');
      });
      video.addEventListener('volumechange', () => {
        const muted = video.muted || video.volume === 0;
        setIcon(muteButton, muted ? 'bx-volume-mute' : 'bx-volume-full', muted ? 'Unmute' : 'Mute');
      });
      video.addEventListener('timeupdate', renderTime);
      video.addEventListener('loadedmetadata', renderTime);
      video.addEventListener('progress', renderBuffered);
      document.addEventListener('fullscreenchange', () => {
        const active = document.fullscreenElement === container;
        setIcon(fullscreenButton, active ? 'bx-exit-fullscreen' : 'bx-fullscreen', active ? 'Exit full screen' : 'Full screen');
      });
      renderTime();
    }

    containers.forEach((container) => {
      const video = container.querySelector('video');
      const overlay = container.querySelector('.play-overlay-v2');
      const label = overlay.querySelector('.play-label');
      const poster = container.querySelector('.showcase-img');
      const defaultLabel = label.textContent;
      let controlsBuilt = false;

      video.controls = false;

      const loadSource = () => {
        if (!video.getAttribute('src') || video.error) video.src = container.dataset.video;
      };

      const showUnavailable = () => {
        container.classList.remove('playing', 'buffering');
        label.textContent = 'Couldn’t load, retry';
      };

      // Resting the mouse on a demo starts loading it, so it plays at once when clicked.
      overlay.addEventListener('pointerenter', (event) => {
        if (event.pointerType !== 'mouse') return;
        loadSource();
        video.preload = 'auto';
      });

      overlay.addEventListener('click', () => {
        pauseAll(container);
        // The demo opens in front of the page, with the project's details next to it.
        window.theatre.open(container);
        label.textContent = defaultLabel;
        if (poster) video.poster = poster.currentSrc || poster.src;
        loadSource();
        if (!controlsBuilt) {
          buildControls(container, video);
          controlsBuilt = true;
        }
        container.classList.add('playing', 'buffering');
        video.play().catch((error) => {
          if (error.name !== 'AbortError') showUnavailable();
        });
      });

      video.addEventListener('playing', () => container.classList.remove('buffering'));
      video.addEventListener('pause', () => container.classList.remove('buffering'));
      video.addEventListener('waiting', () => container.classList.add('buffering'));
      video.addEventListener('error', showUnavailable);
      video.addEventListener('play', () => pauseAll(container));
    });

    // Fetch only each video's header when it nears the screen, so it starts sooner.
    const nearby = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const video = entry.target.querySelector('video');
        if (!video.getAttribute('src')) {
          video.preload = 'metadata';
          video.src = entry.target.dataset.video;
        }
        nearby.unobserve(entry.target);
      });
    }, { rootMargin: '400px 0px' });

    const visibility = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) return;
        const video = entry.target.querySelector('video');
        if (!video.paused) video.pause();
      });
    }, { threshold: 0.2 });
    containers.forEach((container) => {
      nearby.observe(container);
      visibility.observe(container);
    });

    return { pauseAll };
  }

  function initProjects(videos) {
    const list = document.querySelector('.projects-list');
    const cards = [...document.querySelectorAll('.project-showcase')];
    const sideItems = [...document.querySelectorAll('.nav-item-wrapper')];
    const filterButtons = [...document.querySelectorAll('.filter-btn')];
    let visibleCards = cards;
    let activeId = null;
    let layoutFrame = null;
    let tops = [];
    let screenWidth = window.innerWidth;
    let screenHeight = window.innerHeight;

    const listTop = () => list.getBoundingClientRect().top + window.scrollY;

    // Sticky cards report their stuck position, so document positions come from card heights.
    const cardTops = () => {
      let top = listTop();
      return visibleCards.map((card) => {
        top += parseFloat(getComputedStyle(card).marginTop) || 0;
        const cardTop = top;
        top += card.offsetHeight;
        return cardTop;
      });
    };

    // Where a card sticks: below the navbar on phones, or higher if it is taller than the screen.
    const tabBarSpace = () => (TAB_BAR.matches ? 84 : 0);
    const stickLimit = () => (isStackedLayout() ? 0 : nav.getBoundingClientRect().bottom + 10);

    // A card taller than the screen scrolls to its bottom edge before it sticks.
    // Runs when sizes change, never while scrolling. Every measurement is taken before the next change.
    const updateStickyOffsets = () => {
      const spare = Math.min(...visibleCards.map((card) => {
        const info = card.querySelector('.showcase-info');
        const { paddingTop, paddingBottom } = getComputedStyle(info);
        return screenHeight - info.firstElementChild.offsetHeight - parseFloat(paddingTop) - parseFloat(paddingBottom) - 1;
      }));
      list.style.setProperty('--visual-height', `${Math.round(Math.min(Math.max(spare, 220), screenHeight * 0.54))}px`);

      const limit = stickLimit();
      const lowest = screenHeight - tabBarSpace();
      const heights = visibleCards.map((card) => card.offsetHeight);
      visibleCards.forEach((card, index) => {
        card.style.setProperty('--stick-top', `${Math.min(limit, lowest - heights[index])}px`);
        card.style.setProperty('--previous-height', `${index ? heights[index - 1] : 0}px`);
      });
      const start = listTop();
      tops = cardTops().map((top) => top - start);
    };

    const syncActiveProject = () => {
      if (!visibleCards.length) return;
      // The list can move when something above it changes size, so its place is read fresh.
      const probe = window.innerHeight * 0.4 - list.getBoundingClientRect().top;
      let activeIndex = 0;
      tops.forEach((top, index) => {
        if (top <= probe) activeIndex = index;
      });

      const activeCard = visibleCards[activeIndex];
      const id = activeCard.dataset.project;
      if (id === activeId) return;

      activeId = id;
      cards.forEach((card) => card.classList.toggle('current', card === activeCard));
      sideItems.forEach((item) => item.classList.toggle('active', item.dataset.project === id));
      // A stuck card stays "in view" beneath the next one, so its video is paused here.
      if (getComputedStyle(activeCard).position === 'sticky') videos.pauseAll(activeCard.querySelector('.video-container'));
    };

    const scheduleLayoutUpdate = () => {
      if (layoutFrame) return;
      layoutFrame = requestAnimationFrame(() => {
        layoutFrame = null;
        updateStickyOffsets();
        syncActiveProject();
      });
    };

    let scrollFrame = null;
    const scheduleActiveProject = () => {
      if (scrollFrame) return;
      scrollFrame = requestAnimationFrame(() => {
        scrollFrame = null;
        syncActiveProject();
      });
    };

    // Phones change height as the address bar slides away. Resizing the cards for that would make them jump mid-scroll.
    const touch = window.matchMedia('(hover: none), (pointer: coarse)');
    const onResize = () => {
      if (touch.matches && window.innerWidth === screenWidth) return;
      screenWidth = window.innerWidth;
      screenHeight = window.innerHeight;
      scheduleLayoutUpdate();
    };

    // The white thumb slides between the filters.
    const thumb = document.createElement('span');
    thumb.className = 'filter-thumb';
    document.querySelector('.projects-filters').prepend(thumb);
    const moveThumb = () => {
      const active = filterButtons.find((button) => button.classList.contains('active'));
      thumb.style.width = `${active.offsetWidth}px`;
      thumb.style.height = `${active.offsetHeight}px`;
      thumb.style.transform = `translate(${active.offsetLeft}px, ${active.offsetTop}px)`;
    };
    window.addEventListener('resize', moveThumb);
    document.fonts?.ready.then(moveThumb);

    const applyFilter = (filter) => {
      filterButtons.forEach((button) => {
        const isActive = button.dataset.filter === filter;
        button.classList.toggle('active', isActive);
        button.setAttribute('aria-pressed', String(isActive));
      });
      moveThumb();

      visibleCards = cards.filter((card) => {
        if (filter === 'all') return true;
        return filter === 'top' ? card.dataset.priority === 'top' : card.dataset.category === filter;
      });
      cards.forEach((card) => {
        card.style.display = visibleCards.includes(card) ? '' : 'none';
      });

      let position = 0;
      const visibleIds = new Set(visibleCards.map((card) => card.dataset.project));
      const orderedItems = cards
        .map((card) => sideItems.find((item) => item.dataset.project === card.dataset.project));
      orderedItems.forEach((item) => {
        const isVisible = visibleIds.has(item.dataset.project);
        item.style.display = isVisible ? '' : 'none';
        if (isVisible) {
          position += 1;
          item.querySelector('.nav-no').textContent = String(position).padStart(2, '0');
        }
      });

      activeId = null;
      videos.pauseAll();
      updateStickyOffsets();
    };

    filterButtons.forEach((button) => {
      button.addEventListener('click', () => {
        applyFilter(button.dataset.filter);
        if (window.scrollY > listTop()) {
          window.scrollTo({ top: listTop(), behavior: 'auto' });
        }
        syncActiveProject();
      });
    });

    const scrollToProject = (id) => {
      const index = visibleCards.findIndex((card) => card.dataset.project === id);
      if (index === -1) return;
      const navOffset = stickLimit();
      window.scrollTo({ top: cardTops()[index] - navOffset, behavior: 'smooth' });
    };

    sideItems.forEach((item) => {
      item.addEventListener('click', () => scrollToProject(item.dataset.project));
      item.addEventListener('keydown', (event) => {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        event.preventDefault();
        scrollToProject(item.dataset.project);
      });
    });

    const initialFilter = document.querySelector('.filter-btn.active')?.dataset.filter || 'all';
    applyFilter(initialFilter);
    syncActiveProject();

    const resizeObserver = new ResizeObserver(scheduleLayoutUpdate);
    cards.forEach((card) => resizeObserver.observe(card));
    window.addEventListener('resize', onResize);
    window.addEventListener('scroll', scheduleActiveProject, { passive: true });

    return {
      // Scrolls to a project, showing every project first if the current filter hides it.
      reveal(id) {
        if (!visibleCards.some((card) => card.dataset.project === id)) applyFilter('all');
        requestAnimationFrame(() => scrollToProject(id));
      }
    };
  }

  // Results and dots in the search graph ask for a section or a project by its id.
  function initReveal() {
    document.addEventListener('reveal', (event) => {
      const project = event.detail.match(/^project-(\d+)$/);
      if (project) projects.reveal(project[1]);
      else document.getElementById(event.detail)?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }

  // Looping animations pause in sections that are off screen, so the phone only draws what you can see.
  function initResting() {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(({ target, isIntersecting }) => target.classList.toggle('resting', !isIntersecting));
    }, { rootMargin: '120px 0px' });
    document.querySelectorAll('section[id]').forEach((section) => observer.observe(section));
  }

  // Draws each job as a span on a shared time axis, the way a request trace does.
  function initTrace() {
    const trace = document.getElementById('trace');
    const rows = [...trace.querySelectorAll('li')];
    const toMonths = (value) => {
      const [year, month] = value.split('-').map(Number);
      return year * 12 + month - 1;
    };
    const today = new Date();
    const now = today.getFullYear() * 12 + today.getMonth() + 1;
    const start = Math.min(...rows.map((row) => toMonths(row.dataset.from))) - 2;
    const percent = (month) => `${((month - start) / (now - start)) * 100}%`;

    const describe = (months) => {
      const years = Math.floor(months / 12);
      const rest = months % 12;
      return [years && `${years} ${years === 1 ? 'year' : 'years'}`, rest && `${rest} ${rest === 1 ? 'month' : 'months'}`]
        .filter(Boolean).join(' ');
    };

    const axis = document.createElement('div');
    axis.className = 'trace-axis';
    axis.setAttribute('aria-hidden', 'true');
    for (let year = Math.ceil(start / 12); year * 12 < now; year += 1) {
      const tick = document.createElement('span');
      tick.style.left = percent(year * 12);
      // The newest year can sit too close to the edge to label.
      tick.textContent = now - year * 12 > 2 ? year : '';
      axis.append(tick);
    }
    trace.parentElement.prepend(axis);

    const drawings = [];
    rows.forEach((row) => {
      const from = toMonths(row.dataset.from);
      const to = row.dataset.to ? toMonths(row.dataset.to) + 1 : now;
      const track = document.createElement('div');
      track.className = 'track';
      const bar = document.createElement('span');
      bar.className = row.dataset.to ? 'bar' : 'bar running';
      bar.style.left = percent(from);
      const label = document.createElement('span');
      label.className = 'bar-label';
      const share = (to - from) / (now - start);
      if (share > 0.2) {
        // Inside its bar, so the bar uncovers it.
        bar.append(label);
      } else {
        // Too short to hold its label, so the label sits after it, or before it near the edge.
        label.classList.add('outside');
        if ((to - start) / (now - start) < 0.75) label.style.left = percent(to);
        else label.style.right = `calc(100% - ${percent(from)})`;
        track.append(label);
      }
      track.prepend(bar);
      row.append(track);

      // Draws the job up to a share of its length, with the label counting along.
      let drawn = -1;
      drawings.push((progress) => {
        if (progress === drawn) return;
        drawn = progress;
        bar.style.width = `${share * progress * 100}%`;
        const months = Math.max(1, Math.round((to - from) * progress));
        window.craft.rollTo(label, describe(months) + (row.dataset.to || progress < 1 ? '' : ' so far'));
        row.style.setProperty('--drawn', progress.toFixed(3));
        row.classList.toggle('complete', progress === 1);
      });
    });

    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      drawings.forEach((draw) => draw(1));
      return;
    }

    // Each bar follows the scroll: it starts as its row comes up from the bottom and is done by mid-screen.
    let queued = false;
    const update = () => {
      queued = false;
      const height = window.innerHeight;
      const tops = rows.map((row) => row.getBoundingClientRect().top);
      tops.forEach((top, index) => {
        const progress = (height * 0.9 - top) / (height * 0.45);
        drawings[index](Math.min(Math.max(progress, 0), 1));
      });
    };
    const queue = () => {
      if (queued) return;
      queued = true;
      requestAnimationFrame(update);
    };
    window.addEventListener('scroll', queue, { passive: true });
    window.addEventListener('resize', queue);
    update();
  }

  function initContactForm() {
    const form = document.getElementById('contactForm');
    const submitButton = document.getElementById('submitBtn');
    const status = document.getElementById('formMessage');
    let hideTimer = null;

    const showStatus = (type, text) => {
      clearTimeout(hideTimer);
      status.className = `form-message ${type}`;
      status.textContent = text;
      status.hidden = false;
    };

    const showFailure = (name, message) => {
      showStatus('error', "Your message couldn't be sent. Your text is still in the form, or you can ");
      const link = document.createElement('a');
      const subject = encodeURIComponent(`Portfolio enquiry from ${name}`);
      link.href = `mailto:${CONTACT_EMAIL}?subject=${subject}&body=${encodeURIComponent(message)}`;
      link.textContent = 'send it by email instead';
      status.append(link, '.');
    };

    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      const formData = new FormData(form);

      submitButton.disabled = true;
      submitButton.textContent = 'Sending...';
      showStatus('info', 'Sending your message...');

      try {
        const response = await fetch('/', {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: new URLSearchParams(formData).toString(),
          signal: AbortSignal.timeout(CONTACT_TIMEOUT_MS)
        });
        if (!response.ok) throw new Error(`Form endpoint returned ${response.status}`);

        form.reset();
        showStatus('success', "Message sent! I'll get back to you soon.");
        hideTimer = setTimeout(() => {
          status.hidden = true;
        }, 6000);
      } catch (error) {
        console.error('Contact form failed:', error);
        if (OPENED_AS_FILE) {
          showStatus('error', OPENED_AS_FILE_MESSAGE);
        } else {
          showFailure(formData.get('name'), formData.get('message'));
        }
      } finally {
        submitButton.disabled = false;
        submitButton.textContent = 'Send Message';
      }
    });
  }

  function initChatbot() {
    const button = document.getElementById('chatbotButton');
    const panel = document.getElementById('chatbotWindow');
    const closeButton = document.getElementById('chatbotClose');
    const messages = document.getElementById('chatbotMessages');
    const input = document.getElementById('chatbotInput');
    const sendButton = document.getElementById('chatbotSend');

    const SECTIONS = {
      home: 'home',
      search: 'search',
      about: 'about',
      focus: 'systems',
      systems: 'systems',
      skills: 'skills',
      experience: 'experience',
      education: 'experience',
      projects: 'projects',
      contact: 'contact'
    };
    const NAVIGATION_PATTERN = /^(?:(?:please\s+)?(?:go to|take me to|navigate to|jump to|scroll to|open|show(?: me)?)\s+)?(?:the\s+|your\s+|his\s+)?(home|search|about|focus|systems|skills|experience|education|projects|contact)(?:\s+(?:section|page))?[\s.!]*$/i;
    const GREETING_PATTERN = /^(?:hi|hello|hey|hii+|greetings|namaste)(?:\s+there)?[\s.!]*$/i;

    // Where the chat is a sheet from the bottom of the screen (see chat.css).
    const SHEET = window.matchMedia('(max-width: 600px), (max-height: 500px)');

    const HEADER_SPACE = 128;

    // Projects a reply can link to, from the data behind the search graph.
    const linkable = JSON.parse(document.getElementById('graphData').textContent)
      .filter((item) => item.kind === 'project' && item.href.startsWith('#project-'));

    const openPanel = () => {
      panel.classList.add('active');
      document.body.classList.add('chat-open');
      button.classList.add('seen');
      const time = document.getElementById('chatTime');
      if (!time.textContent) {
        const today = document.createElement('b');
        today.textContent = 'Today';
        time.append(today, ` ${new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`);
      }
      // On phones the keyboard would cover the sheet as it opens, so focus waits for a tap.
      if (!SHEET.matches) input.focus();
    };

    const closePanel = () => {
      panel.classList.remove('active');
      document.body.classList.remove('chat-open');
      if (panel.contains(document.activeElement)) button.focus({ preventScroll: true });
    };

    const addMessage = (text, sender) => {
      const wrapper = document.createElement('div');
      wrapper.className = `message ${sender}-message`;
      const content = document.createElement('div');
      content.className = 'message-content';
      const paragraph = document.createElement('p');
      paragraph.textContent = text;
      content.append(paragraph);
      wrapper.append(content);
      messages.append(wrapper);
      messages.scrollTop = messages.scrollHeight;
      return { wrapper, paragraph };
    };

    // Turns email and web addresses in a reply into links.
    const setLinkedText = (paragraph, text) => {
      const ADDRESS = /([\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?:https?:\/\/)?(?:[\w-]+\.)+(?:com|in|org|app|dev|io)(?:\/[\w./-]*[\w/-])?)/gi;
      const parts = text.split(ADDRESS).map((part, index) => {
        if (index % 2 === 0) return part;
        const link = document.createElement('a');
        link.textContent = part;
        if (part.includes('@')) {
          link.href = `mailto:${part}`;
        } else {
          link.href = part.startsWith('http') ? part : `https://${part}`;
          link.target = '_blank';
          link.rel = 'noopener noreferrer';
        }
        return link;
      });
      paragraph.replaceChildren(...parts);
    };

    // Shows a card for the first two projects a reply names; tapping one goes there.
    const addProjectCards = (text) => {
      const position = (project) => text.search(new RegExp(`\\b${project.name}\\b`, 'i'));
      const named = linkable.filter((project) => position(project) >= 0)
        .sort((a, b) => position(a) - position(b)).slice(0, 2);
      named.forEach((project) => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'chat-card';
        const image = document.createElement('img');
        image.src = document.querySelector(`${project.href} .showcase-img`).getAttribute('src');
        image.alt = '';
        const title = document.createElement('strong');
        title.textContent = project.name;
        const about = document.createElement('span');
        about.textContent = project.about;
        card.append(image, title, about);
        card.addEventListener('click', () => {
          if (SHEET.matches) closePanel();
          document.dispatchEvent(new CustomEvent('reveal', { detail: project.href.slice(1) }));
        });
        const wrapper = document.createElement('div');
        wrapper.className = 'message bot-message';
        wrapper.append(card);
        messages.append(wrapper);
      });
    };

    // "Delivered" sits under the newest question only, once its answer is back.
    const markDelivered = () => {
      messages.querySelector('.chat-receipt')?.remove();
      const receipt = document.createElement('p');
      receipt.className = 'chat-receipt';
      receipt.textContent = 'Delivered';
      [...messages.querySelectorAll('.user-message')].pop()?.after(receipt);
    };

    const navigateTo = (sectionId) => {
      const target = document.getElementById(sectionId);
      if (!target) return;
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      setTimeout(closePanel, 800);
    };

    const showTyping = () => {
      const pending = addMessage('', 'bot');
      pending.wrapper.classList.add('pending');
      pending.paragraph.innerHTML = '<span class="typing" role="img" aria-label="Typing"><i></i><i></i><i></i></span>';
      return pending;
    };
    // Long enough for the dots to wave once, even when the answer is instant.
    const TYPING_MS = 900;
    const pause = (time) => new Promise((resolve) => { setTimeout(resolve, time); });

    const askAssistant = async (question) => {
      const pending = showTyping();
      const shown = pause(TYPING_MS);
      sendButton.disabled = true;

      try {
        const response = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: question }),
          signal: AbortSignal.timeout(CHAT_TIMEOUT_MS)
        });
        const reply = response.status === 429
          ? 'That was a lot of questions at once. Try again in a minute.'
          : await response.json().then((data) => data.message || data.error || 'Could you rephrase that?');
        await shown;
        setLinkedText(pending.paragraph, reply);
        markDelivered();
        addProjectCards(reply);
      } catch (error) {
        console.error('Chat failed:', error);
        pending.paragraph.textContent = OPENED_AS_FILE
          ? OPENED_AS_FILE_MESSAGE
          : '';
        if (!OPENED_AS_FILE) setLinkedText(pending.paragraph, `I can't connect right now. You can email Aaryan at ${CONTACT_EMAIL}.`);
      } finally {
        pending.wrapper.classList.remove('pending');
        sendButton.disabled = false;
        // A long reply opens at the question, not at its last line.
        const questionTop = [...messages.querySelectorAll('.user-message')].pop().offsetTop;
        messages.scrollTo({ top: questionTop - HEADER_SPACE, behavior: 'smooth' });
      }
    };

    // The send button only appears once there is something to send.
    const syncSend = () => sendButton.classList.toggle('ready', Boolean(input.value.trim()));

    const handleMessage = () => {
      const question = input.value.trim();
      if (!question || sendButton.disabled) return;
      addMessage(question, 'user');
      input.value = '';
      syncSend();

      if (GREETING_PATTERN.test(question)) {
        const pending = showTyping();
        pause(TYPING_MS).then(() => {
          pending.wrapper.classList.remove('pending');
          pending.paragraph.textContent = 'Hi! Ask me about hiring Aaryan, freelance web work, or his skills and experience.';
          messages.scrollTop = messages.scrollHeight;
        });
        return;
      }

      const navigation = question.match(NAVIGATION_PATTERN);
      if (navigation) {
        addMessage(`Taking you to ${navigation[1].toLowerCase()}...`, 'bot');
        navigateTo(SECTIONS[navigation[1].toLowerCase()]);
        return;
      }

      askAssistant(question);
    };

    button.addEventListener('click', openPanel);
    // Pressing Enter in the search section sends the question here.
    document.addEventListener('ask', (event) => {
      openPanel();
      input.value = event.detail;
      handleMessage();
    });
    closeButton.addEventListener('click', closePanel);
    sendButton.addEventListener('click', handleMessage);
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') handleMessage();
    });
    input.addEventListener('input', syncSend);

    document.querySelectorAll('.suggest-chip').forEach((chip) => {
      chip.addEventListener('click', () => {
        if (sendButton.disabled) return;
        input.value = chip.dataset.ask;
        handleMessage();
        chip.remove();
      });
    });

    // Messages stop above the suggestions, which take one or two rows and shrink as they are used.
    const footer = panel.querySelector('.chatbot-footer');
    new ResizeObserver(() => messages.style.setProperty('--footer-height', `${footer.offsetHeight}px`)).observe(footer);

    document.getElementById('chatBackdrop').addEventListener('click', closePanel);
    // A click anywhere outside the chat closes it. The path is read, not the target, because a used suggestion is already gone.
    document.addEventListener('click', (event) => {
      if (!panel.classList.contains('active')) return;
      const path = event.composedPath();
      if (!path.includes(panel) && !path.includes(button)) closePanel();
    });
    document.getElementById('chatbotContact').addEventListener('click', closePanel);
    initSheet(panel, SHEET, closePanel);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && panel.classList.contains('active')) closePanel();
    });
  }

  // Only on large screens with a mouse. It re-checks when the window or device mode changes.
  function initCursor() {
    const query = window.matchMedia('(hover: hover) and (pointer: fine) and (min-width: 1025px)');
    const dot = document.getElementById('cursor-dot');
    const ring = document.getElementById('cursor-ring');
    const INTERACTIVE = 'a, button, input, textarea, select, label, .project-showcase, .nav-item-wrapper, .chatbot-button';
    let mouseX = -100;
    let mouseY = -100;
    let ringX = -100;
    let ringY = -100;

    let enabled = false;
    let frame = null;

    const animateRing = () => {
      if (!enabled) {
        frame = null;
        return;
      }
      ringX += (mouseX - ringX) * 0.18;
      ringY += (mouseY - ringY) * 0.18;
      ring.style.transform = `translate(${ringX}px, ${ringY}px) translate(-50%, -50%)`;
      frame = requestAnimationFrame(animateRing);
    };

    const setEnabled = (on) => {
      enabled = on;
      document.body.classList.toggle('custom-cursor', on);
      if (on && !frame) frame = requestAnimationFrame(animateRing);
    };

    query.addEventListener('change', () => setEnabled(query.matches));
    window.addEventListener('pointerdown', (event) => {
      if (event.pointerType !== 'mouse') setEnabled(false);
    }, { passive: true });
    window.addEventListener('pointermove', (event) => {
      if (event.pointerType === 'mouse' && query.matches && !enabled) setEnabled(true);
    }, { passive: true });
    setEnabled(query.matches);

    window.addEventListener('mousemove', (event) => {
      mouseX = event.clientX;
      mouseY = event.clientY;
      dot.style.transform = `translate(${mouseX}px, ${mouseY}px) translate(-50%, -50%)`;
    }, { passive: true });

    // Native video controls need the system cursor, so the custom one hides over them.
    document.addEventListener('mouseover', (event) => {
      const overVideo = Boolean(event.target.closest('.video-container.playing video'));
      const interactive = Boolean(event.target.closest(INTERACTIVE));
      document.body.classList.toggle('cursor-over-video', overVideo);
      ring.classList.toggle('hovered', interactive && !overVideo);
      dot.style.opacity = interactive ? '0' : '1';
    });
  }

  // Keeps the chat button off the footer, and on touch screens tucks it away while scrolling down.
  // On phones: drag the chat down by its header to close it, and keep it above the keyboard.
  function initSheet(panel, sheet, close) {
    const header = document.getElementById('chatbotHeader');
    let startY = null;
    let pull = 0;

    header.addEventListener('pointerdown', (event) => {
      if (!sheet.matches || event.target.closest('a, button')) return;
      startY = event.clientY;
      pull = 0;
      panel.classList.add('dragging');
      header.setPointerCapture(event.pointerId);
    });
    header.addEventListener('pointermove', (event) => {
      if (startY === null) return;
      pull = event.clientY - startY;
      // Pulling up only gives a little.
      panel.style.transform = `translateY(${pull > 0 ? pull : pull / 8}px)`;
    });
    const release = () => {
      if (startY === null) return;
      startY = null;
      panel.classList.remove('dragging');
      panel.style.transform = '';
      if (pull > 110) close();
    };
    header.addEventListener('pointerup', release);
    header.addEventListener('pointercancel', release);

    const view = window.visualViewport;
    if (!view) return;
    const fit = () => {
      const covered = Math.max(0, window.innerHeight - view.height - view.offsetTop);
      panel.style.setProperty('--keyboard', `${covered > 80 ? covered : 0}px`);
      panel.style.setProperty('--view-height', `${view.height}px`);
    };
    view.addEventListener('resize', fit);
    view.addEventListener('scroll', fit);
    fit();
  }

  function initChatDock() {
    const container = document.querySelector('.chatbot-container');
    const button = document.getElementById('chatbotButton');
    const footer = document.querySelector('.footer');
    const touch = window.matchMedia('(hover: none) and (pointer: coarse)');
    const GAP = 16;
    const SCROLL_THRESHOLD = 6;
    const REVEAL_AFTER_MS = 900;
    let lift = 0;
    let lastY = window.scrollY;
    let frame = null;
    let revealTimer = null;

    // The code sample's tabs also switch by themselves, so the button may rest on them.
    const CLICKABLE = 'a, button:not(.editor-tabs button), input, textarea, select, label, .vp-controls';

    // Where the button sits, from its resolved position, so a tuck animation never skews it.
    const buttonBox = () => {
      const style = getComputedStyle(container);
      const bottom = window.innerHeight - parseFloat(style.bottom);
      const right = window.innerWidth - parseFloat(style.right);
      return { left: right - button.offsetWidth, right, top: bottom - button.offsetHeight, bottom };
    };

    // True when any visible, on-top clickable element touches the button's area.
    const coversSomethingClickable = (box) => {
      const margin = 4;
      return [...document.querySelectorAll(CLICKABLE)].some((element) => {
        if (container.contains(element)) return false;
        const rect = element.getBoundingClientRect();
        if (!rect.width || !rect.height) return false;
        const left = Math.max(rect.left, box.left - margin);
        const right = Math.min(rect.right, box.right + margin);
        const top = Math.max(rect.top, box.top - margin);
        const bottom = Math.min(rect.bottom, box.bottom + margin);
        if (left >= right || top >= bottom) return false;
        // Ignore links hidden beneath a stacked project card.
        const topmost = document.elementsFromPoint((left + right) / 2, (top + bottom) / 2)
          .find((hit) => !container.contains(hit));
        return Boolean(topmost && (element === topmost || element.contains(topmost)));
      });
    };

    const update = () => {
      frame = null;
      const chatOpen = document.body.classList.contains('chat-open');
      // Beside the tab bar the button has its own place, so it never needs to move.
      if (TAB_BAR.matches) {
        lift = 0;
        container.style.removeProperty('--chat-lift');
      }
      if (chatOpen || TAB_BAR.matches) {
        container.classList.remove('tucked', 'blocked');
        return;
      }

      // Raise the button clear of the footer.
      const box = buttonBox();
      const naturalBottom = box.bottom + lift;
      const limit = footer.getBoundingClientRect().top - GAP;
      const newLift = Math.max(0, Math.round(naturalBottom - limit));
      if (newLift !== lift) {
        lift = newLift;
        container.style.setProperty('--chat-lift', `${lift}px`);
      }
      const shift = naturalBottom - lift - box.bottom;
      const finalBox = { ...box, top: box.top + shift, bottom: box.bottom + shift };
      container.classList.toggle('blocked', coversSomethingClickable(finalBox));

      const y = window.scrollY;
      if (touch.matches) {
        if (y > lastY + SCROLL_THRESHOLD) container.classList.add('tucked');
        else if (y < lastY - SCROLL_THRESHOLD) container.classList.remove('tucked');
        clearTimeout(revealTimer);
        revealTimer = setTimeout(() => {
          container.classList.remove('tucked');
          schedule();
        }, REVEAL_AFTER_MS);
      } else {
        container.classList.remove('tucked');
      }
      lastY = y;
    };

    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    document.getElementById('chatbotClose').addEventListener('click', () => setTimeout(schedule, 50));
    window.addEventListener('load', schedule);
    // Hero content slides in, so check again once those entrance animations finish.
    document.addEventListener('animationend', schedule);
    setTimeout(schedule, 1600);
    update();
  }

  function initClock() {
    const clock = document.getElementById('live-clock');
    const formatter = new Intl.DateTimeFormat('en-US', {
      timeZone: 'Asia/Kolkata',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true
    });
    const update = () => {
      window.craft.rollTo(clock, formatter.format(new Date()));
    };
    update();
    setInterval(update, 15000);
  }
});
