/* The engine behind the teaching slides. Every deck in this folder shares it.

   A deck is <main class="deck"> holding <section class="scene"> elements.
   Inside a scene, data-step="3" makes an element appear on the third click
   and data-until="5" makes it leave on the fifth. The scene also gets the
   classes s1, s2, ... for every step reached, and a deck can run its own
   code on each step with Deck.on("scene-id", (step, scene) => { ... }).

   System diagrams are drawn by diagram.js, which must be loaded first. The
   largest number in a diagram's data-lit or data-again counts as a step too.

   What to say goes in <aside class="notes"><p data-n="2">...</p></aside>:
   the note with the largest data-n not above the current step is shown.

   Keys: right arrow, space or click = next, left arrow = back,
   up / down = previous / next scene, N = notes, D = pen, C = clear the pen,
   F = full screen, ? = this list. Nothing is stored in the browser. */

const Deck = (() => {
  const hooks = {};
  const deck = document.querySelector(".deck");
  const scenes = [...deck.querySelectorAll(".scene")];
  let at = 0; // scene
  let step = 0;

  const num = (el, name) => Number(el.dataset[name]);

  const stepsIn = (scene) => {
    if (scene.dataset.steps) return num(scene, "steps");
    const marks = [...scene.querySelectorAll("[data-step], [data-until], [data-lit], [data-again]")].flatMap((el) =>
      [el.dataset.step, el.dataset.until, ...(el.dataset.lit || "").split(","), ...(el.dataset.again || "").split(",")]
        .filter(Boolean)
        .map(Number),
    );
    return Math.max(0, ...marks);
  };
  const counts = scenes.map(stepsIn);

  // --- Furniture: trail, footer, notes, help, pen ---------------------------

  const trail = (document.body.dataset.trail || "").split(",").filter(Boolean);
  for (const scene of scenes) {
    if (!scene.dataset.here) continue;
    const here = scene.dataset.here.split(",");
    const bar = document.createElement("div");
    bar.className = "trail";
    bar.innerHTML = trail
      .map((name) => `<span class="${here.includes(name) ? "here" : ""}">${name}</span>`)
      .join("");
    scene.append(bar);
  }

  const foot = document.createElement("footer");
  foot.className = "deck-foot";
  foot.innerHTML =
    `<span class="where"></span><span class="ticks">${scenes.map(() => "<i></i>").join("")}</span>` +
    `<span class="pen-on">pen on</span><span class="count"></span>`;
  const notes = document.createElement("div");
  notes.className = "deck-notes";
  const help = document.createElement("div");
  help.className = "deck-help";
  help.innerHTML =
    "<dl><dt>→ space click</dt><dd>next</dd><dt>←</dt><dd>back</dd><dt>↑ ↓</dt><dd>previous / next scene</dd>" +
    "<dt>N</dt><dd>what to say</dd><dt>D</dt><dd>pen on / off</dd><dt>C</dt><dd>clear the pen</dd>" +
    "<dt>F</dt><dd>full screen</dd><dt>?</dt><dd>this list</dd></dl>";
  const ink = document.createElement("canvas");
  ink.className = "deck-ink";
  ink.width = 1920;
  ink.height = 1080;
  deck.append(foot, notes, help, ink);

  const ticks = [...foot.querySelectorAll(".ticks i")];
  const title = document.title.split(" · ")[0];

  // --- Showing a step --------------------------------------------------------

  function show() {
    scenes.forEach((scene, i) => {
      const live = i === at;
      const reached = i < at ? counts[i] : live ? step : 0;
      scene.classList.toggle("active", live);
      for (let n = 1; n <= counts[i]; n++) scene.classList.toggle(`s${n}`, n <= reached);
      scene.dataset.at = reached;
      for (const el of scene.querySelectorAll("[data-step]")) el.classList.toggle("on", num(el, "step") <= reached);
      for (const el of scene.querySelectorAll("[data-until]")) el.classList.toggle("gone", num(el, "until") <= reached);
      for (const el of scene.querySelectorAll("[data-lit]")) el.classList.toggle("lit", el.dataset.lit.split(",").map(Number).includes(reached));
      // The arrow this click is about: its dot runs along it (see diagram.js).
      for (const el of scene.querySelectorAll(".link")) {
        const when = [el.dataset.step || 0, ...(el.dataset.again || "").split(",").filter(Boolean)].map(Number);
        el.classList.toggle("now", live && reached > 0 && when.includes(reached));
      }
      ticks[i].style.setProperty("--p", i < at ? 1 : live ? (counts[i] ? step / counts[i] : 1) : 0);
    });

    const scene = scenes[at];
    hooks[scene.id]?.(step, scene);

    const said = [...scene.querySelectorAll(".notes [data-n]")].filter((p) => num(p, "n") <= step).pop();
    notes.textContent = said ? said.textContent : "";
    foot.querySelector(".where").innerHTML = `${title} · <b>${scene.dataset.title || ""}</b>`;
    foot.querySelector(".count").textContent = `${at + 1} / ${scenes.length}`;
    history.replaceState(null, "", `#${at + 1}.${step}`);
  }

  function go(scene, toStep) {
    const before = at;
    at = Math.min(Math.max(scene, 0), scenes.length - 1);
    step = Math.min(Math.max(toStep, 0), counts[at]);
    if (at !== before) wipe();
    show();
  }

  const next = () => (step < counts[at] ? go(at, step + 1) : at < scenes.length - 1 && go(at + 1, 0));
  const back = () => (step > 0 ? go(at, step - 1) : at > 0 && go(at - 1, counts[at - 1]));

  // --- The pen ---------------------------------------------------------------

  const pen = ink.getContext("2d");
  let scale = 1;
  let drawing = false;
  const wipe = () => pen.clearRect(0, 0, ink.width, ink.height);
  const point = (e) => {
    const box = ink.getBoundingClientRect();
    return [(e.clientX - box.left) / scale, (e.clientY - box.top) / scale];
  };
  ink.addEventListener("pointerdown", (e) => {
    drawing = true;
    ink.setPointerCapture(e.pointerId);
    pen.strokeStyle = getComputedStyle(deck).getPropertyValue("--accent");
    pen.lineCap = pen.lineJoin = "round";
    pen.beginPath();
    pen.moveTo(...point(e));
  });
  ink.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    pen.lineWidth = 3 + 5 * (e.pressure || 0.5);
    pen.lineTo(...point(e));
    pen.stroke();
    pen.beginPath();
    pen.moveTo(...point(e));
  });
  for (const name of ["pointerup", "pointercancel"]) ink.addEventListener(name, () => (drawing = false));

  // --- Controls --------------------------------------------------------------

  function fit() {
    scale = Math.min(innerWidth / 1920, innerHeight / 1080);
    deck.style.transform = `scale(${scale}) translate(-50%, -50%)`;
  }

  deck.addEventListener("click", (e) => {
    if (deck.classList.contains("drawing") || e.target.closest("a, button")) return;
    if (deck.classList.contains("show-help")) return deck.classList.remove("show-help");
    next();
  });

  addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const actions = {
      ArrowRight: next,
      " ": next,
      PageDown: next,
      ArrowLeft: back,
      PageUp: back,
      ArrowDown: () => go(at + 1, 0),
      ArrowUp: () => go(at - 1, 0),
      Home: () => go(0, 0),
      End: () => go(scenes.length - 1, 0),
      n: () => deck.classList.toggle("show-notes"),
      d: () => deck.classList.toggle("drawing"),
      c: wipe,
      f: () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()),
      "?": () => deck.classList.toggle("show-help"),
      Escape: () => deck.classList.remove("show-help", "drawing"),
    };
    if (actions[key]) {
      e.preventDefault();
      actions[key]();
    }
  });

  addEventListener("resize", fit);
  addEventListener("DOMContentLoaded", () => {
    fit();
    const [s, k] = location.hash.slice(1).split(".").map(Number);
    go((s || 1) - 1, k || 0);
  });

  return { on: (id, fn) => (hooks[id] = fn), go, next, back, counts, scenes };
})();
