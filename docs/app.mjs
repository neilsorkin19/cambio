import { createArmAnimator } from './arms.mjs';

const byId = (id) => document.getElementById(id);
const setText = (id, value) => {
  const node = byId(id);
  if (node) node.textContent = value;
};
const COLORS = ['#dfac64', '#8bcfc2', '#e49ca0', '#a9a1e6'];
const SVG_NS = 'http://www.w3.org/2000/svg';
const FEATURE_EVENTS = new Set(['opening', 'own_peek', 'opponent_peek', 'call', 'call_canceled', 'go_out', 'score']);
const SWAP_EVENTS = new Set(['blind_swap', 'king_exchange']);

function option(value, label) {
  return Object.assign(document.createElement('option'), { value, textContent: label });
}

function cardFace(label, { highlighted = false, xray = false } = {}) {
  const node = document.createElement('span');
  node.className = 'card';
  node.classList.toggle('is-highlighted', highlighted);
  node.setAttribute('role', 'img');
  if (label === -1) {
    node.classList.add('is-empty');
    node.setAttribute('aria-label', 'Empty slot');
  } else if (label == null) {
    node.classList.add('face-down');
    node.setAttribute('aria-label', 'Face-down card');
  } else {
    const suit = label.at(-1);
    const rank = document.createElement('span');
    const mark = document.createElement('span');
    rank.className = 'card-rank';
    mark.className = 'card-suit';
    rank.textContent = label.slice(0, -1);
    mark.textContent = suit;
    node.classList.toggle('is-red', suit === '♥' || suit === '♦');
    node.classList.toggle('is-xray', xray);
    node.setAttribute('aria-label', (xray ? 'X-ray, ' : '') + label);
    node.append(rank, mark);
  }
  return node;
}

function edgeToward(from, to, padding) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const ratio = Math.min((from.width / 2 + padding) / Math.abs(dx), (from.height / 2 + padding) / Math.abs(dy), 0.5);
  return { x: from.x + dx * ratio, y: from.y + dy * ratio };
}

function loadReplay({ frames, names, cards, seed }, guide) {
  const controls = new AbortController();
  const bind = (id, event, handler) => byId(id)?.addEventListener(event, handler, { signal: controls.signal });
  const chapters = guide?.chapters ?? [];
  const state = { index: 0, viewer: chapters[0]?.viewer ?? 0, xray: false, playing: false };
  const playButton = byId('play-pause');
  const timeline = byId('timeline');
  const table = byId('game-table');
  const knowledgeToggle = byId('knowledge-lines-toggle');
  const knowledgeLayer = byId('knowledge-lines');
  const knowledgeNote = byId('knowledge-lines-note');
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const label = (id) => Number.isInteger(id) && id >= 0 ? cards[id] : id;
  const current = () => frames[state.index];
  const lastIndex = frames.length - 1;
  const openingByRound = new Map(frames.flatMap((frame, index) => frame.e === 'opening' ? [[frame.r, index]] : []));
  const speed = () => Number(byId('speed-select')?.value) || 1;
  const frameDuration = (frame = current()) => (FEATURE_EVENTS.has(frame.e) ? 2400 : 1400) / speed();
  const seatId = (player) => (player - state.viewer + names.length) % names.length;
  const armAnimator = table && createArmAnimator(table, {
    getSeat: (player) => byId('hand-heading-' + seatId(player)) ?? byId('seat-' + seatId(player)),
    getCard: (player, slot) => byId('hand-' + seatId(player))?.querySelector('[data-slot="' + slot + '"]'),
    getPile: () => byId('draw-discard'),
    getDeck: () => byId('draw-deck'),
    colors: COLORS,
  });
  let timer = null;
  let animation = null;
  const guidePanel = byId('replay-guide');
  const guideSteps = byId('guide-steps');
  const guideReveal = byId('guide-reveal');
  const chapterButtons = chapters.map((chapter) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = chapter.label;
    button.addEventListener('click', () => openChapter(chapter), { signal: controls.signal });
    return button;
  });
  if (guidePanel) guidePanel.hidden = !chapters.length;
  guideSteps?.replaceChildren(...chapterButtons);

  function activeChapter() {
    return state.index <= guide?.end ? chapters.findLastIndex(({ at }) => at <= state.index) : -1;
  }

  function renderGuide() {
    if (!chapters.length) return;
    const active = activeChapter();
    const chapter = chapters[active];
    const note = chapter
      ? (state.xray ? chapter.revealNote : undefined) ??
        (state.viewer === chapter.viewer ? chapter.viewNote : undefined) ?? chapter.note
      : 'You’re watching the full match. Return to the key moments any time.';
    chapterButtons.forEach((button, i) => {
      if (i === active) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    });
    setText('guide-note', note);
    setText('guide-next', active < 0 || active === chapters.length - 1 ? 'Restart guide' : 'Next key moment');
    if (guideReveal) {
      guideReveal.hidden = !chapter?.revealNote;
      guideReveal.textContent = state.xray ? 'Hide payoff' : 'Reveal payoff';
      guideReveal.setAttribute('aria-pressed', String(state.xray));
    }
  }

  function describe(frame) {
    const { a, e } = frame;
    const who = names[a.player];
    const target = names[a.target];
    const visible = state.xray || state.viewer === a.player;
    switch (e) {
      case 'opening':
        return [names[frame.starter] + ' opens the round.', 'Everyone privately checks their two closest cards. The discard pile starts empty.'];
      case 'draw':
        return a.source === 'discard'
          ? [who + ' takes ' + label(a.card) + ' from the discard pile.', 'Everyone can see the card.']
          : [who + (visible ? ' draws ' + label(a.card) + '.' : ' draws from the deck.'), 'The draw is private.'];
      case 'replace':
        return [who + ' replaces card ' + (a.slot + 1) + '.', visible
          ? 'The outgoing card is ' + label(a.outgoing) + '. ' + who + ' sees it before the table.'
          : who + ' privately checks the outgoing card before revealing it.'];
      case 'discard':
        return [who + ' discards ' + label(a.card) + '.', 'The matching window opens.'];
      case 'own_peek':
      case 'opponent_peek': {
        const action = who + ' peeks at ' + (e === 'own_peek' ? 'their own card ' : target + '’s card ') + (a.slot + 1) + '.';
        const detail = state.xray && state.viewer !== a.player
          ? who + ' sees ' + label(a.card) + '; X-ray also reveals it in this view.'
          : state.viewer === a.player
            ? 'Only you see ' + label(a.card) + '.'
            : 'Only ' + who + ' sees the card; it stays face down from this seat.';
        return [action, detail];
      }
      case 'blind_swap':
        return [who + ' swaps cards with ' + target + '.', 'Players who saw either card can track its new position.'];
      case 'king_exchange':
        return [who + ' exchanges cards with ' + target + '.', 'The Black King lets ' + who + ' choose whether to keep the peeked card.'];
      case 'match': {
        const owner = names[a.owner];
        const transfersCard = a.target !== a.player || (a.target !== a.owner && a.stack_count >= 3);
        const detail = 'Card ' + a.stack_count + ' on ' + owner + '’s matching stack.' +
          (transfersCard
            ? ' ' + owner + ' must pass a card face down to ' + target + '.'
            : ' No punishment card changes hands yet.');
        return [who + ' matches ' + label(a.card) + (a.target === a.player ? ' from their own set.' : ' from ' + target + '’s set.'), detail];
      }
      case 'wrong_grab':
        return [who + ' reveals ' + label(a.card) + ' on a wrong grab.', 'The table learns its position.'];
      case 'stack_penalty':
        return [who + ' gives ' + target + ' a face-down punishment card.',
          state.xray ? 'X-ray shows ' + label(a.card) + '.'
            : frame.views[state.viewer][a.target]?.[a.slot] === a.card
              ? 'From this seat, you can track it as ' + label(a.card) + ' from earlier play.'
              : 'There is no peek when the card is received.'];
      case 'deck_penalty':
        return [who + ' draws a punishment card.', state.xray ? 'X-ray shows ' + label(a.card) + '.' : 'The card goes face down in a new slot.'];
      case 'forget_position':
        return visible
          ? [who + ' loses track of ' + (a.slots.length === 1 ? 'a card position.' : 'some card positions.'), 'A remembered card may still leave a clue.']
          : ['Between actions', ''];
      case 'call':
        return [who + ' calls Cambio.', 'Everyone else gets one final turn. ' + who + ' then takes the last turn.'];
      case 'call_canceled':
        return [who + '’s Cambio call is canceled.', 'The caller went out. Clockwise play resumes.'];
      case 'go_out':
        return [who + ' goes out.', 'Their round score is zero.'];
      case 'reshuffle':
        return ['The deck is reshuffled.', 'The top discard stays face up.'];
      case 'score': {
        const failed = a.scores.findIndex((total, player) => total > a.raw_scores[player]);
        const title = frame.winner == null ? 'Round scores' : names[frame.winner] + ' wins the game.';
        return [title, a.scores.map((score, i) => names[i] + ' ' + score).join(' · ') +
          (failed < 0 ? '' : '. ' + names[failed] + ' takes the 10-point Cambio penalty.')];
      }
      default:
        return ['Between actions', ''];
    }
  }

  function renderSeats(frame, perspective) {
    for (let position = 0; position < names.length; position++) {
      const player = (position + state.viewer) % names.length;
      const hand = byId('hand-' + position);
      const seat = byId('seat-' + position);
      const name = byId('hand-heading-' + position) ?? byId('hand-label-' + position);
      if (name) name.textContent = names[player] + (player === state.viewer ? ' · POV' : '') +
        (frame.caller === player && frame.e !== 'score' ? ' · Cambio' : '');
      seat?.classList.toggle('is-active', frame.active === player && frame.e !== 'score');
      seat?.classList.toggle('is-out', frame.out[player]);
      seat?.style.setProperty('--seat-color', COLORS[player]);
      if (seat) seat.dataset.seat = player;
      if (!hand) continue;
      hand.setAttribute('aria-label', names[player] + '’s set');
      const viewerRows = Math.ceil(perspective[player].length / 2);
      hand.replaceChildren(...perspective[player].map((known, slot) => {
        const { a, e } = frame;
        const faceDownGift = e === 'stack_penalty' && a.target === player && a.slot === slot && !state.xray;
        const shown = faceDownGift ? null : known ?? (state.xray ? frame.actual[player][slot] : null);
        const privateEvent = e === 'own_peek' || e === 'opponent_peek';
        const highlighted = SWAP_EVENTS.has(e)
          ? (a.player === player && a.slot === slot) || (a.target === player && a.target_slot === slot)
          : (a.target ?? a.player) === player && a.slot === slot &&
            (!privateEvent || state.viewer === a.player || state.xray);
        const card = cardFace(label(shown), { highlighted, xray: known == null && shown != null });
        if (faceDownGift && known != null) {
          const memory = document.createElement('span');
          memory.className = 'card-memory';
          memory.textContent = label(known);
          memory.setAttribute('aria-hidden', 'true');
          card.setAttribute('aria-label', 'Face-down card tracked from earlier as ' + label(known));
          card.append(memory);
        }
        card.dataset.seat = player;
        card.dataset.slot = slot;
        card.dataset.cardSeat = player;
        card.dataset.owner = player;
        if (player === state.viewer) {
          // Keep each card's slot identity, but put slot 0 nearest the viewer.
          card.style.gridRow = String(viewerRows - Math.floor(slot / 2));
          card.style.gridColumn = String(slot % 2 + 1);
        }
        if (privateEvent && player === a.target && slot === a.slot && !state.xray) {
          card.title = state.viewer === a.player
            ? 'You see this card during the private peek.'
            : names[a.player] + ' sees this card during a private peek.';
        }
        return card;
      }));
    }
  }

  function renderKnowledgeLines(frame) {
    if (!table || !knowledgeLayer) return;
    const enabled = Boolean(knowledgeToggle?.checked);
    const cardNodes = table.querySelectorAll('.hand [data-slot]');
    knowledgeLayer.toggleAttribute('hidden', !enabled || frame.e === 'score');
    if (knowledgeNote) knowledgeNote.hidden = !enabled || frame.e === 'score';
    if (!enabled || frame.e === 'score') {
      knowledgeLayer.replaceChildren();
      cardNodes.forEach((card) => card.removeAttribute('aria-description'));
      return;
    }
    const bounds = table.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    knowledgeLayer.setAttribute('viewBox', `0 0 ${bounds.width} ${bounds.height}`);
    const position = (node) => {
      const box = node.getBoundingClientRect();
      return { x: box.left - bounds.left + box.width / 2, y: box.top - bounds.top + box.height / 2,
        width: box.width, height: box.height };
    };
    const seats = names.map((_, player) => byId('hand-heading-' + seatId(player)));
    const anchors = seats.map((seat) => seat && position(seat));
    const links = document.createDocumentFragment();
    for (const node of cardNodes) {
      const player = Number(node.dataset.seat);
      const slot = Number(node.dataset.slot);
      const card = frame.actual[player][slot];
      const knowers = [];
      if (card != null && card >= 0) {
        const source = position(node);
        frame.views.forEach((seen, viewer) => {
          if (seen[player]?.[slot] !== card || !anchors[viewer]) return;
          const start = edgeToward(source, anchors[viewer], 1);
          const end = edgeToward(anchors[viewer], source, 2);
          const line = document.createElementNS(SVG_NS, 'line');
          for (const [key, value] of Object.entries({ x1: start.x, y1: start.y, x2: end.x, y2: end.y,
            stroke: COLORS[viewer], 'data-card-seat': player, 'data-slot': slot, 'data-knower': viewer })) {
            line.setAttribute(key, value);
          }
          links.append(line);
          knowers.push(names[viewer]);
        });
      }
      if (knowers.length) node.setAttribute('aria-description', 'Known by ' + knowers.join(', '));
      else node.removeAttribute('aria-description');
    }
    knowledgeLayer.replaceChildren(links);
  }

  function renderOdds(frame, perspective) {
    const forecast = frame.odds[state.viewer];
    setText('odds-summary', names[state.viewer] + ' estimates ' + forecast.self +
      '% to win the game and ' + forecast.round + '% to finish this round tied for lowest or better.');
    const located = perspective[state.viewer].filter((id) => id != null && id >= 0).length;
    const clues = frame.clues[state.viewer].map(([id]) => label(id));
    setText('knowledge', located + ' own cards located · Set estimate ' + forecast.estimate.toFixed(1) +
      ' points · Middle 80% ' + forecast.range.join('–') +
      (clues.length ? ' · Unplaced clues ' + clues.join(', ') : ''));
    const oddsBars = byId('odds-bars');
    if (oddsBars) oddsBars.replaceChildren(...names.map((name, i) => {
      const row = document.createElement('div');
      const text = document.createElement('span');
      const track = document.createElement('div');
      const fill = document.createElement('span');
      const percent = document.createElement('strong');
      row.className = 'odds-row';
      text.textContent = name;
      track.className = 'odds-track';
      track.setAttribute('aria-hidden', 'true');
      fill.className = 'odds-fill';
      fill.style.width = forecast.all[i] + '%';
      fill.style.backgroundColor = COLORS[i];
      track.append(fill);
      percent.textContent = forecast.all[i] + '%';
      row.append(text, track, percent);
      return row;
    }));
  }

  function renderScore(frame) {
    const scoreboard = byId('scoreboard');
    if (!scoreboard) return;
    scoreboard.replaceChildren(...names.map((name, player) => {
      const row = document.createElement('div');
      const playerName = document.createElement('span');
      const points = document.createElement('strong');
      row.className = 'score-row';
      row.classList.toggle('is-current', player === state.viewer);
      row.style.setProperty('--seat-color', COLORS[player]);
      playerName.textContent = name;
      const score = frame.e === 'score' ? frame.a.scores[player] : 0;
      points.textContent = frame.totals[player] + score;
      if (frame.e === 'score') points.title = score + ' points this round';
      row.append(playerName, points);
      return row;
    }));
  }

  function renderLog() {
    const log = byId('live-log');
    if (!log) return;
    const visible = frames.slice(Math.max(0, state.index - 5), state.index + 1).reverse()
      .filter((frame) => frame.e !== 'forget_position' || frame.a.player === state.viewer || state.xray);
    log.replaceChildren(...visible.map((frame) => {
      const entry = document.createElement(log.matches('ol,ul') ? 'li' : 'p');
      entry.textContent = describe(frame)[0];
      return entry;
    }));
  }

  function render() {
    const frame = current();
    const perspective = frame.e === 'score' ? frame.actual : frame.views[state.viewer];
    const [title, detail] = describe(frame);
    setText('event-title', title);
    setText('table-status', title);
    setText('event-detail', detail);
    setText('round-number', frame.r);
    setText('player-turn', frame.e === 'score' ? 'Scoring' : names[frame.active] + ' to play');
    setText('deck-count', frame.deck + ' cards');
    setText('discard-label', frame.top == null ? '—' : label(frame.top));
    const discard = byId('draw-discard');
    discard?.classList.toggle('is-red', frame.top != null && /[♥♦]/u.test(label(frame.top)));
    discard?.setAttribute('aria-label', frame.top == null ? 'Empty discard pile' : 'Top discard, ' + label(frame.top));
    setText('match-depth', frame.count || 0);
    const pending = byId('drawn-card');
    if (pending) {
      pending.replaceChildren();
      if (frame.pending) {
        const [player, id, publicCard] = frame.pending;
        const visible = publicCard || player === state.viewer;
        pending.append(cardFace(visible || state.xray ? label(id) : null, { xray: state.xray && !visible }));
      } else {
        pending.append(cardFace(-1));
      }
    }
    setText('timeline-label', (state.index + 1) + ' / ' + frames.length);
    if (timeline) {
      timeline.value = state.index;
      timeline.setAttribute('aria-valuetext', 'Round ' + frame.r + ', action ' + (state.index + 1) + ' of ' + frames.length);
    }
    if (byId('round-select')) byId('round-select').value = frame.r;
    if (byId('step-back')) byId('step-back').disabled = state.index === 0;
    if (byId('step-action')) byId('step-action').disabled = state.index === lastIndex;
    renderSeats(frame, perspective);
    renderKnowledgeLines(frame);
    renderOdds(frame, perspective);
    renderScore(frame);
    renderLog();
    renderGuide();
    setText('replay-seed', 'Replay seed ' + seed);
    const overlay = byId('overlay');
    if (overlay) overlay.hidden = true;
  }

  function updatePlayLabel() {
    if (!playButton) return;
    const text = state.playing ? 'Pause' : state.index === lastIndex ? 'Replay' : 'Play';
    playButton.textContent = text;
    playButton.setAttribute('aria-label', text + ' playback');
  }

  function stop() {
    state.playing = false;
    clearTimeout(timer);
    timer = null;
    animation?.abort();
    animation = null;
    armAnimator?.clear();
    updatePlayLabel();
  }

  function openChapter(chapter) {
    stop();
    state.viewer = chapter.viewer;
    state.xray = false;
    if (byId('view-select')) byId('view-select').value = state.viewer;
    if (byId('xray-toggle')) byId('xray-toggle').checked = false;
    setIndex(chapter.at, SWAP_EVENTS.has(frames[chapter.at]?.e));
  }

  function playCardSwap(sources, signal) {
    if (!table || !sources.length || signal.aborted) return false;
    const tableBounds = table.getBoundingClientRect();
    const cardAt = (player, slot) => byId('hand-' + seatId(player))?.querySelector('[data-slot="' + slot + '"]');
    const flights = sources.map((source) => {
      const destination = cardAt(source.to, source.toSlot);
      if (!destination) return null;
      const bounds = destination.getBoundingClientRect();
      const card = source.node;
      card.classList.add('card-swap-flight');
      card.setAttribute('aria-hidden', 'true');
      card.removeAttribute('title');
      Object.assign(card.style, {
        left: (source.left - tableBounds.left) + 'px',
        top: (source.top - tableBounds.top) + 'px',
        width: source.width + 'px',
        height: source.height + 'px',
      });
      const previousVisibility = destination.style.visibility;
      destination.style.visibility = 'hidden';
      table.append(card);
      return { card, destination, previousVisibility, dx: bounds.left - source.left, dy: bounds.top - source.top };
    }).filter(Boolean);
    if (!flights.length) return false;

    knowledgeLayer?.classList.add('is-card-swap-animating');
    let cleaned = false;
    const cleanup = (cancel = false) => {
      if (cleaned) return;
      cleaned = true;
      signal.removeEventListener('abort', onAbort);
      for (const flight of flights) {
        if (cancel) flight.animation?.cancel();
        flight.destination.style.visibility = flight.previousVisibility;
        flight.card.remove();
      }
      knowledgeLayer?.classList.remove('is-card-swap-animating');
      renderKnowledgeLines(current());
    };
    const onAbort = () => cleanup(true);
    signal.addEventListener('abort', onAbort, { once: true });
    if (signal.aborted) {
      cleanup(true);
      return false;
    }
    const duration = 820 / speed();
    const animations = flights.map((flight) => {
      const { dx, dy } = flight;
      flight.animation = flight.card.animate([
        { transform: 'translate3d(0, 0, 0) scale(1)' },
        { transform: 'translate3d(' + dx / 2 + 'px, ' + dy / 2 + 'px, 0) scale(1.08)' },
        { transform: 'translate3d(' + dx + 'px, ' + dy + 'px, 0) scale(1)' },
      ], { duration, easing: 'ease-in-out', fill: 'both' });
      return flight.animation.finished;
    });
    Promise.all(animations).then(() => cleanup()).catch(() => cleanup(true));
    return true;
  }

  function setIndex(index, animate = false) {
    index = Math.min(lastIndex, Math.max(0, index));
    animation?.abort();
    animation = null;
    armAnimator?.clear();
    const frame = frames[index];
    if (animate && !motion.matches && index > 0 && SWAP_EVENTS.has(frame.e)) {
      // A guide jump may skip several frames or change the viewer. Rebuild the
      // immediately preceding board so the cards start from that viewpoint.
      state.index = index - 1;
      render();
      const action = frame.a;
      const transfers = [
        { from: action.player, fromSlot: action.slot, to: action.target, toSlot: action.target_slot },
        { from: action.target, fromSlot: action.target_slot, to: action.player, toSlot: action.slot },
      ];
      const cardAt = (player, slot) => byId('hand-' + seatId(player))?.querySelector('[data-slot="' + slot + '"]');
      const sources = transfers.map((transfer) => {
        const node = cardAt(transfer.from, transfer.fromSlot);
        if (!node) return null;
        const bounds = node.getBoundingClientRect();
        return { ...transfer, node: node.cloneNode(true), left: bounds.left, top: bounds.top,
          width: bounds.width, height: bounds.height };
      }).filter(Boolean);
      const controller = new AbortController();
      animation = controller;
      state.index = index;
      render();
      if (!playCardSwap(sources, controller.signal)) animation = null;
    } else {
      if (animate && !motion.matches && index === state.index + 1 && armAnimator) {
        animation = new AbortController();
        // Resolve arm anchors against the previous frame, where the grabbed card still exists.
        Promise.resolve(armAnimator.play(frame, { speed: speed(), signal: animation.signal })).catch((error) => {
          if (error.name !== 'AbortError') console.warn('Replay animation could not run.', error);
        });
      }
      state.index = index;
      render();
    }
    updatePlayLabel();
  }

  function nextVisibleIndex(from, direction) {
    let index = from + direction;
    while (index > 0 && index < lastIndex) {
      const frame = frames[index];
      if (frame.e !== 'forget_position' || frame.a.player === state.viewer || state.xray) break;
      index += direction;
    }
    return index;
  }

  function tick() {
    if (!state.playing) return;
    setIndex(nextVisibleIndex(state.index, 1), true);
    if (state.index === lastIndex) {
      state.playing = false;
      updatePlayLabel();
      return;
    }
    timer = setTimeout(tick, frameDuration());
  }

  function step(direction) {
    stop();
    setIndex(nextVisibleIndex(state.index, direction), direction > 0);
  }

  function togglePlay() {
    if (state.playing) return stop();
    if (state.index === lastIndex) setIndex(0);
    state.playing = true;
    updatePlayLabel();
    timer = setTimeout(tick, frameDuration());
  }

  function jump(event) {
    stop();
    let index = frames.findIndex((frame, i) => i > state.index && frame.e === event);
    if (index < 0) index = frames.findIndex((frame) => frame.e === event);
    if (index >= 0) setIndex(index);
  }

  if (timeline) timeline.max = lastIndex;
  if (byId('xray-toggle')) byId('xray-toggle').checked = false;
  byId('round-select')?.replaceChildren(...Array.from(openingByRound.keys(), (round) => option(round, 'Round ' + round)));
  if (byId('view-select')) {
    byId('view-select').replaceChildren(...names.map((name, i) => option(i, name)));
    byId('view-select').value = state.viewer;
  }
  if (chapters.length) {
    bind('guide-next', 'click', () => openChapter(chapters[(activeChapter() + 1) % chapters.length]));
    bind('guide-reveal', 'click', () => {
      state.xray = !state.xray;
      if (byId('xray-toggle')) byId('xray-toggle').checked = state.xray;
      render();
    });
  }
  bind('play-pause', 'click', togglePlay);
  bind('step-back', 'click', () => step(-1));
  bind('step-action', 'click', () => step(1));
  bind('timeline', 'input', (event) => {
    stop();
    setIndex(Number(event.target.value));
  });
  bind('round-select', 'change', (event) => {
    stop();
    setIndex(openingByRound.get(Number(event.target.value)));
  });
  bind('view-select', 'change', (event) => {
    state.viewer = Number(event.target.value);
    render();
  });
  bind('xray-toggle', 'change', (event) => {
    state.xray = event.target.checked;
    render();
  });
  bind('knowledge-lines-toggle', 'change', () => renderKnowledgeLines(current()));
  const knowledgeResize = table && new ResizeObserver(() => {
    if (knowledgeToggle?.checked) renderKnowledgeLines(current());
  });
  knowledgeResize?.observe(table);
  bind('speed-select', 'change', () => {
    if (!state.playing) return;
    clearTimeout(timer);
    timer = setTimeout(tick, frameDuration());
  });
  bind('jump-call', 'click', () => jump('call'));
  bind('jump-match', 'click', () => jump('match'));
  bind('jump-score', 'click', () => jump('score'));
  document.addEventListener('keydown', (event) => {
    if (event.target.matches?.('input, select, button, a, textarea, [contenteditable]')) return;
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      event.preventDefault();
      step(event.key === 'ArrowRight' ? 1 : -1);
    } else if (event.key === ' ') {
      event.preventDefault();
      togglePlay();
    }
  }, { signal: controls.signal });
  render();
  updatePlayLabel();
  return () => {
    stop();
    controls.abort();
    knowledgeResize?.disconnect();
    table?.querySelector('.arm-animation-layer')?.remove();
  };
}

async function fetchData(filename) {
  const response = await fetch(new URL(filename, import.meta.url));
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
}

const games = await fetchData('./games.json').catch(() => [{ id: 'default', title: 'Game 1', file: 'replay-data.json' }]);
const gameSelect = byId('game-select');
const replayChoices = Array.from(document.querySelectorAll('[data-replay]'));
const cache = new Map();
let disposeReplay;
let request = 0;

async function openGame(selected, updateUrl = false) {
  const game = games.find(({ id }) => String(id) === String(selected)) ?? games[0];
  if (!game) return;
  const loading = ++request;
  if (gameSelect) gameSelect.setAttribute('aria-busy', 'true');
  try {
    if (!cache.has(game.file)) cache.set(game.file, await fetchData(game.file));
    if (loading === request) {
      disposeReplay?.();
      disposeReplay = loadReplay(cache.get(game.file), game.guide);
      if (gameSelect) gameSelect.value = game.id;
      replayChoices.forEach((button) => button.setAttribute('aria-pressed', String(button.dataset.replay === game.id)));
      if (updateUrl) {
        const url = new URL(location.href);
        url.searchParams.set('game', game.id);
        history.replaceState(null, '', url);
      }
    }
  } catch (error) {
    if (loading === request) setText('table-status', 'Could not load the replay. Choose a game to try again.');
    console.error(error);
  } finally {
    if (loading === request) gameSelect?.removeAttribute('aria-busy');
  }
}

gameSelect?.replaceChildren(...games.map((game) => option(game.id, game.title)));
gameSelect?.addEventListener('change', (event) => openGame(event.target.value, true));
replayChoices.forEach((button) => button.addEventListener('click', () => openGame(button.dataset.replay, true)));
await openGame(new URLSearchParams(location.search).get('game') ?? gameSelect?.value);
