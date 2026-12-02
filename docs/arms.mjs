const SVG = "http://www.w3.org/2000/svg";
const SLEEVES = ["#3b836c", "#ab5f4d", "#5378aa", "#947b44"];
const SKIN = ["#e0ae87", "#c58e66", "#ecc2a0", "#ad7755"];

function svg(document, name, attributes = {}) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

function smooth(t) {
  const bounded = Math.max(0, Math.min(1, t));
  return bounded * bounded * (3 - 2 * bounded);
}

function between(a, b, t) {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
}

function arc(a, b, t, lift) {
  const position = between(a, b, smooth(t));
  position.y -= Math.sin(Math.PI * t) * lift;
  return position;
}

function armGraphic(document, color, skin) {
  const group = svg(document, "g");
  const sleeve = svg(document, "path", {
    fill: color, stroke: "#162421", "stroke-width": 1.8, "stroke-linejoin": "round",
  });
  const crease = svg(document, "path", {
    fill: "none", stroke: "#fff", "stroke-width": 1.25, "stroke-linecap": "round", opacity: .32,
  });
  const grip = svg(document, "g");
  const cuff = svg(document, "path", {
    d: "M-17 -7 L-9 -6 L-9 6 L-17 7 Z", fill: color, stroke: "#162421", "stroke-width": 1.1,
  });
  const fingers = svg(document, "path", {
    d: "M-10 -5 C-5 -5 -5 -7 -1 -7 L3 -7 Q6 -6 5 -3 L10 -3 Q13 -2 11 0 Q14 2 11 4 L6 4 Q6 7 2 7 L-3 6 L-10 5 Z",
    fill: skin, stroke: "#442b22", "stroke-width": 1.05, "stroke-linejoin": "round",
  });
  const seams = svg(document, "path", {
    d: "M5 -.9 L10 -.9 M4 2 L10 2 M-3 -3 Q0 -4 3 -2",
    fill: "none", stroke: "#684538", "stroke-width": .75, opacity: .7, "stroke-linecap": "round",
  });
  const carried = svg(document, "g", { visibility: "hidden" });
  carried.append(
    svg(document, "rect", {
      x: 3, y: -19, width: 18, height: 26, rx: 3, fill: "#33554e",
      stroke: "#fff4da", "stroke-width": 1.4,
    }),
    svg(document, "path", {
      d: "M7 -15 H17 V3 H7 Z M8 -13 L16 1 M16 -13 L8 1",
      fill: "none", stroke: "#a2b9a4", "stroke-width": .65,
    }),
  );
  const tap = svg(document, "circle", {
    r: 12, fill: "none", stroke: color, "stroke-width": 2, opacity: 0,
  });
  grip.append(cuff, fingers, carried, seams);
  group.append(tap, sleeve, crease, grip);
  return { group, sleeve, crease, grip, carried, tap };
}

function pose(parts, home, contact, phase, direction) {
  const { grip, sleeve, crease, carried, tap, group } = parts;
  const dx = contact.x - home.x;
  const dy = contact.y - home.y;
  const distance = Math.hypot(dx, dy) || 1;
  const ux = dx / distance;
  const uy = dy / distance;
  const nx = -uy;
  const ny = ux;
  const bend = Math.min(distance * .19, 32) * direction;
  const elbow = {
    x: home.x + dx * .43 + nx * bend,
    y: home.y + dy * .43 + ny * bend,
  };
  const handAngle = Math.atan2(contact.y - elbow.y, contact.x - elbow.x);
  const hx = Math.cos(handAngle);
  const hy = Math.sin(handAngle);
  const wrist = { x: contact.x - hx * 13, y: contact.y - hy * 13 };
  const originWidth = Math.min(11, distance * .16);
  const elbowWidth = Math.min(8, distance * .13);
  const wristWidth = Math.min(5, distance * .075);
  function side(p, width) {
    return `${p.x + nx * width} ${p.y + ny * width}`;
  }
  sleeve.setAttribute("d", [
    "M", side(home, originWidth), "Q", side(elbow, elbowWidth * 1.6), side(wrist, wristWidth),
    "L", side(wrist, -wristWidth), "Q", side(elbow, -elbowWidth * 1.25), side(home, -originWidth), "Z",
  ].join(" "));
  crease.setAttribute("d", [
    "M", side(between(home, elbow, .12), originWidth * .42),
    "Q", side(elbow, elbowWidth * .58), side(between(elbow, wrist, .62), wristWidth * .5),
  ].join(" "));
  grip.setAttribute("transform", `translate(${contact.x} ${contact.y}) rotate(${handAngle * 180 / Math.PI})`);
  carried.setAttribute("visibility", phase.holding ? "visible" : "hidden");
  tap.setAttribute("cx", phase.target.x);
  tap.setAttribute("cy", phase.target.y);
  tap.setAttribute("r", 7 + phase.pulse * 13);
  tap.setAttribute("opacity", phase.pulse ? .5 * (1 - phase.pulse) : 0);
  group.setAttribute("opacity", Math.min(phase.opacity, distance / 10));
}

/**
 * Animate recorded card movements over the rendered table.
 * Getters return live DOM elements for a seat, a hand slot, or either pile.
 */
export function createArmAnimator(table, options = {}) {
  if (!table?.ownerDocument) throw new TypeError("An arm animator needs a table element.");
  const document = table.ownerDocument;
  const window = document.defaultView;
  const getSeat = options.getSeat ?? (seat => table.querySelector(`#seat-${seat} h2, #seat-${seat}, [data-seat="${seat}"]`));
  const getCard = options.getCard ?? ((owner, slot) => table.querySelector(
    `#hand-${owner} [data-slot="${slot}"], [data-owner="${owner}"][data-slot="${slot}"], [data-card-seat="${owner}"][data-slot="${slot}"]`,
  ));
  const getPile = options.getPile ?? (() => table.querySelector("#draw-discard, [data-pile='discard']"));
  const getDeck = options.getDeck ?? (() => table.querySelector("#draw-deck, [data-pile='deck']"));
  const colors = options.colors ?? SLEEVES;
  if (window.getComputedStyle(table).position === "static") table.style.position = "relative";
  const layer = svg(document, "svg", {
    class: "arm-animation-layer", "aria-hidden": "true", focusable: "false", "pointer-events": "none",
  });
  Object.assign(layer.style, {
    position: "absolute", inset: "0", width: "100%", height: "100%",
    overflow: "visible", pointerEvents: "none", zIndex: "20",
  });
  table.append(layer);
  const reducedMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)");
  const running = new Set();

  function scene(event, bounds) {
    const data = event.a ?? event;
    const type = String(event.e ?? data.type ?? data.event ?? "").replaceAll("-", "_");
    const actor = data.player ?? data.actor ?? data.seat;
    if (!Number.isInteger(actor)) return null;
    const spot = element => {
      if (!element?.getBoundingClientRect) return null;
      const box = element.getBoundingClientRect();
      if (!box.width && !box.height) return null;
      return {
        x: (box.left + box.width / 2 - bounds.left) * bounds.xScale,
        y: (box.top + box.height / 2 - bounds.top) * bounds.yScale,
      };
    };
    const home = spot(getSeat(actor));
    if (!home) return null;
    const owner = data.target ?? data.owner ?? actor;
    const locate = (player, slot) => Number.isInteger(slot) ? spot(getCard(player, slot)) : null;
    const targetCard = locate(owner, data.target_slot ?? data.targetSlot ?? data.slot);
    let target;
    let drop;
    let carrying = false;
    let direction = actor % 2 ? -1 : 1;
    switch (type) {
      case "grab":
      case "match":
        target = targetCard;
        drop = spot(getPile());
        break;
      case "wrong_grab":
      case "peek":
      case "power_peek":
      case "own_peek":
      case "opponent_peek":
        target = targetCard;
        break;
      case "draw":
        target = spot(data.source === "discard" ? getPile() : getDeck());
        drop = locate(actor, data.destinationSlot) ?? spot(getSeat(actor)) ?? home;
        break;
      case "discard":
        target = targetCard ?? spot(getPile());
        drop = targetCard ? spot(getPile()) : null;
        carrying = !targetCard;
        break;
      case "replace":
        target = targetCard;
        carrying = true;
        break;
      case "stack_penalty":
      case "gift":
        target = locate(actor, data.fromSlot ?? data.from_slot) ?? targetCard ?? spot(getSeat(owner));
        drop = data.fromSlot == null && data.from_slot == null ? null : targetCard;
        carrying = !drop;
        break;
      case "deck_penalty":
        target = spot(getDeck());
        drop = targetCard ?? home;
        break;
      case "swap":
      case "exchange":
      case "blind_swap":
      case "king_exchange":
        target = targetCard;
        drop = locate(actor, data.ownSlot ?? data.own_slot ?? data.slot);
        direction = -direction;
        break;
      default:
        return null;
    }
    if (!target) return null;
    return { actor, home, target, drop, carrying, direction };
  }

  function animate(route, speed, signal) {
    if (signal?.aborted) return Promise.resolve();
    const { actor, home, target, drop, carrying, direction } = route;
    const parts = armGraphic(document, colors[actor] || SLEEVES[actor % 4], SKIN[actor % 4]);
    layer.append(parts.group);
    const reduce = !!reducedMotion?.matches;
    const duration = (reduce ? 155 : drop ? 560 : 360) / speed;
    let token;
    let timer;
    return new Promise(resolve => {
      const stop = () => {
        if (!running.delete(stop)) return;
        if (token != null) window.cancelAnimationFrame(token);
        if (timer != null) window.clearTimeout(timer);
        signal?.removeEventListener("abort", stop);
        parts.group.remove();
        resolve();
      };
      running.add(stop);
      signal?.addEventListener("abort", stop, { once: true });
      if (reduce) {
        pose(parts, home, drop ?? target, { target, opacity: .85, pulse: .35, holding: !!drop || carrying }, direction);
        timer = window.setTimeout(stop, duration);
        return;
      }
      let start;
      const tick = now => {
        if (start === undefined) start = now;
        const t = Math.min(1, (now - start) / duration);
        const reachEnd = drop ? .44 : .64;
        const dropStart = .51;
        const dropEnd = .9;
        let point = target;
        if (t <= reachEnd) point = arc(home, target, t / reachEnd, 6);
        else if (drop && t > dropStart) point = arc(target, drop, Math.min(1, (t - dropStart) / (dropEnd - dropStart)), 13);
        pose(parts, home, point, {
          target,
          opacity: t < .12 ? smooth(t / .12) : t > .86 ? 1 - smooth((t - .86) / .14) : 1,
          pulse: t >= reachEnd && t <= reachEnd + .24 ? (t - reachEnd) / .24 : 0,
          holding: carrying || !!drop && t >= reachEnd && t <= dropEnd,
        }, direction);
        if (t < 1) token = window.requestAnimationFrame(tick);
        else stop();
      };
      token = window.requestAnimationFrame(tick);
    });
  }

  async function play(events, { speed = 1, signal } = {}) {
    const rect = table.getBoundingClientRect();
    if (!(rect.width && rect.height) || signal?.aborted) return;
    const width = table.clientWidth || rect.width;
    const height = table.clientHeight || rect.height;
    layer.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const bounds = { left: rect.left, top: rect.top, xScale: width / rect.width, yScale: height / rect.height };
    const timelineSpeed = Number.isFinite(speed) && speed > 0 ? speed : 1;
    const routes = (Array.isArray(events) ? events : [events]).filter(Boolean)
      .map(event => scene(event, bounds)).filter(Boolean);
    await Promise.all(routes.map(route => animate(route, timelineSpeed, signal)));
  }

  function clear() {
    for (const stop of running) stop();
  }

  return { play, clear };
}
