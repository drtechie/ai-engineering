/* Draws the system diagrams of the teaching slides. Load it before deck.js,
   which counts the steps of a scene when it starts.

   <div class="diagram" id="request"></div>

   diagram("request", {
     size: [1700, 640],
     zones: [{ at: [0, 0, 800, 640], label: "Your side", step: 1 }],
     nodes: {
       app: { at: [40, 200, 260, 110], title: "Your code", text: "builds the request", step: 1 },
       llm: { at: [900, 200, 260, 110], title: "Model", kind: "model", step: 2, lit: [4, 5] },
     },
     links: [{ from: "app", to: "llm", label: "text", step: 2 }],
     texts: [{ at: [40, 600], text: "a loose line of text", step: 3 }],
   });

   kind:  ours (default: our code), model, store, doc, person, outside, bad, good
   step:  the click it appears on; until: the click it leaves on
   lit:   the clicks on which a box is picked out in the accent color
   A link runs from side to side: from: "app.right", to: "llm.left". Without a
   side it picks one. via: [[x, y], ...] adds corners, and
   start and end (both, as [x, y]) replace the sides. dashed: true for work
   that nobody waits for. A dot runs along a link on the click it appears, and
   on every click listed in again: [...]. */

function diagram(id, { size: [width, height], zones = [], nodes = {}, links = [], texts = [] }) {
  const escape = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;");
  const steps = (item) =>
    (item.step ? ` data-step="${item.step}"` : "") +
    (item.until ? ` data-until="${item.until}"` : "") +
    (item.lit ? ` data-lit="${item.lit}"` : "") +
    (item.again ? ` data-again="${item.again}"` : "");

  const lines = (text, x, y, gap, cls, anchor = "middle") =>
    String(text)
      .split("\n")
      .map((line, i) => `<text class="${cls}" x="${x}" y="${y + i * gap}" text-anchor="${anchor}">${escape(line)}</text>`)
      .join("");

  function shape(kind, x, y, w, h) {
    if (kind === "store") {
      const r = 13;
      return (
        `<path class="body" d="M${x} ${y + r} V${y + h - r} A${w / 2} ${r} 0 0 0 ${x + w} ${y + h - r} V${y + r}"/>` +
        `<ellipse class="body" cx="${x + w / 2}" cy="${y + r}" rx="${w / 2}" ry="${r}"/>`
      );
    }
    if (kind === "doc") {
      const f = 24;
      return (
        `<path class="body" d="M${x} ${y} H${x + w - f} L${x + w} ${y + f} V${y + h} H${x} Z"/>` +
        `<path class="body fold" d="M${x + w - f} ${y} V${y + f} H${x + w}"/>`
      );
    }
    const round = kind === "person" ? h / 2 : 10;
    return `<rect class="body" x="${x}" y="${y}" width="${w}" height="${h}" rx="${round}"/>`;
  }

  function node({ at: [x, y, w, h], title = "", text = "", kind = "ours", ...rest }) {
    const heads = title ? String(title).split("\n").length : 0;
    const subs = text ? String(text).split("\n").length : 0;
    const tall = heads * 34 + subs * 28;
    const top = y + (h - tall) / 2 + (kind === "store" ? 11 : 0);
    return (
      `<g class="node ${kind}"${steps(rest)}>${shape(kind, x, y, w, h)}` +
      (heads ? lines(title, x + w / 2, top + 26, 34, "title") : "") +
      (subs ? lines(text, x + w / 2, top + heads * 34 + 21, 28, "text") : "") +
      `</g>`
    );
  }

  const middle = ([x, y, w, h]) => [x + w / 2, y + h / 2];
  const side = ([x, y, w, h], name) =>
    ({ left: [x, y + h / 2], right: [x + w, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] })[name];

  function ends(link) {
    const [a, sideA] = link.from.split(".");
    const [b, sideB] = link.to.split(".");
    if (!nodes[a] || !nodes[b]) throw new Error(`diagram ${id}: no box for link ${link.from} -> ${link.to}`);
    const [ax, ay] = middle(nodes[a].at);
    const [bx, by] = middle(nodes[b].at);
    if (link.start && link.end) return [link.start, link.end];
    const flat = Math.abs(bx - ax) > Math.abs(by - ay);
    const out = sideA || (flat ? (bx > ax ? "right" : "left") : by > ay ? "bottom" : "top");
    const into = sideB || (flat ? (bx > ax ? "left" : "right") : by > ay ? "top" : "bottom");
    const start = side(nodes[a].at, out);
    const end = side(nodes[b].at, into);
    if (link.shift) for (const point of [start, end]) (flat ? (point[1] += link.shift) : (point[0] += link.shift));
    return [start, end];
  }

  function connect(link) {
    const [start, end] = ends(link);
    const points = [start, ...(link.via || []), end];
    const path = "M" + points.map((p) => p.join(" ")).join(" L");
    // The label sits on the longest stretch of the line, or where the link says.
    let best = 0;
    let where = start;
    points.slice(1).forEach((p, i) => {
      const long = Math.hypot(p[0] - points[i][0], p[1] - points[i][1]);
      if (long > best) [best, where] = [long, [(p[0] + points[i][0]) / 2, (p[1] + points[i][1]) / 2]];
    });
    const [lx, ly] = link.labelAt || [where[0], where[1] - 14 - 26 * (String(link.label || "").split("\n").length - 1)];
    return (
      `<g class="link${link.dashed ? " dashed" : ""}${link.kind ? " " + link.kind : ""}"${steps(link)}>` +
      `<path class="line" d="${path}" marker-end="url(#${id}-head)"/>` +
      `<circle class="packet" r="10" style="offset-path: path('${path}')"/>` +
      (link.label ? lines(link.label, lx, ly, 26, "label", link.anchor) : "") +
      `</g>`
    );
  }

  const zone = ({ at: [x, y, w, h], label, kind = "", ...rest }) =>
    `<g class="zone ${kind}"${steps(rest)}><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="16"/>` +
    lines(label, x + 22, y + 36, 28, "zone-label", "start") +
    `</g>`;

  const loose = ({ at: [x, y], text, kind = "", anchor = "start", ...rest }) =>
    `<g class="loose ${kind}"${steps(rest)}>${lines(text, x, y, 34, "text", anchor)}</g>`;

  document.getElementById(id).innerHTML =
    `<svg viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">` +
    `<defs><marker id="${id}-head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">` +
    `<path d="M0 0 L10 5 L0 10 Z" fill="context-stroke"/></marker></defs>` +
    zones.map(zone).join("") +
    links.map(connect).join("") +
    Object.values(nodes).map(node).join("") +
    texts.map(loose).join("") +
    `</svg>`;
}
