// Build chart series from the stored arrays. Index t always denotes the action row.
const palette = ["#007d78", "#be4a32", "#4166ad", "#96600d", "#805a97", "#627837"];
const color = i => palette[i % palette.length];
const fmt = v => v == null ? "—" : Math.abs(v) >= 1e4 || (v && Math.abs(v) < .001)
  ? v.toExponential(2) : v.toFixed(3);
const percent = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
const indexName = (record, field, i) => record.labels[field]?.[i] || field.slice(0, -1) + " " + i;
function seriesFor(record, view) {
  const d = record.lower || record;
  const series = [];
  const add = (name, values, dashed = false) => {
    series.push({name, values, dashed, ink:color(series.length)});
  };
  if (view === "Tracking") {
    d.states[0].forEach((_, i) => {
      add("World " + i, d.states.slice(1).map(row => row[i]));
      add("Estimate " + i, d.belief_means.slice(1).map(row => row[i][0]), true);
    });
  } else if (view === "Energy") {
    add("Free energy", d.free_energy);
    if (d.complexity) {
      add("Complexity", d.complexity);
      add("−Accuracy", d.accuracy.map(v => -v), true);
    }
  } else if (view === "Goals") {
    record.goal_preferences.forEach((_, i) => {
      let decision = 0;
      add("Goal " + i, d.actions.map((_, t) => {
        if (record.decision_steps[decision + 1] === t) decision++;
        return record.upper_posteriors[decision][i];
      }));
    });
  } else if (view === "Controls") {
    d.actions[0].forEach((_, i) => add("Control " + i, d.actions.map(row => row[i])));
  } else {
    const actions = view === "Actions";
    const data = actions ? d.policy_posteriors : d.beliefs.slice(1);
    data[0].forEach((_, i) => {
      add(indexName(d, actions ? "actions" : "states", i), data.map(row => row[i]));
    });
  }
  return series;
}

function svg(parent, kind, attrs, text = "") {
  const child = document.createElementNS("http://www.w3.org/2000/svg", kind);
  for (const [key, value] of Object.entries(attrs)) child.setAttribute(key, value);
  child.textContent = text;
  parent.append(child);
  return child;
}

// Keep the static paths mounted during playback. Only the selected marks move.
function drawTimeline(graph, series, view) {
  graph.replaceChildren();
  const n = series[0].values.length;
  const probability = ["Beliefs", "Actions", "Goals"].includes(view);
  const width = Math.max(160, graph.clientWidth);
  const left = probability ? 44 : 70, right = width - 16, top = 24;
  const floor = graph.clientHeight - 34, span = right - left;
  const x = i => n > 1 ? left + span * (i / (n - 1)) : left + span / 2;
  let lo = 0, hi = probability ? 1 : 0;
  if (!probability) {
    for (const line of series) for (const v of line.values) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (hi === lo) hi = 1;
  }
  // Normalize the bounds first so large opposite-signed values stay finite.
  const scale = Math.max(Math.abs(lo), Math.abs(hi));
  const y = v => top + (floor - top) * ((hi/scale - v/scale) / (hi/scale - lo/scale));
  for (let j = 0; j <= 4; j++) {
    const v = lo * (1 - j/4) + hi * (j/4);
    const at = floor - j * (floor - top) / 4;
    svg(graph, "line", {x1:left, x2:right, y1:at, y2:at, stroke:"#dce4e3"});
    const label = probability ? Math.round(v * 100) + "%" :
      Math.abs(v) >= 1e4 ? v.toExponential(2) : Number(v.toPrecision(3)).toString();
    svg(graph, "text", {x:left - 7, y:at + 4, "text-anchor":"end"}, label);
  }
  const ticks = Math.min(n - 1, Math.max(1, Math.floor(span / 64)));
  for (let j = 0; j <= ticks; j++) {
    const i = Math.round(j * (n - 1) / (ticks || 1));
    svg(graph, "text", {x:x(i), y:floor + 21, "text-anchor":"middle"}, i);
  }
  for (const {values, ink, dashed} of series) {
    const points = values.map((v,i) => {
      const xx = x(i).toFixed(2), yy = y(v).toFixed(2);
      if (!i) return "M" + xx + " " + yy;
      return view === "Goals" ? "H" + xx + "V" + yy : "L" + xx + " " + yy;
    }).join("");
    if (series.length <= 2) {
      svg(graph, "path", {fill:ink, opacity:.075, d:points + "V" + floor + "H" + x(0) + "Z"});
    }
    svg(graph, "path", {stroke:ink, fill:"none", d:points, "stroke-width":2.25,
      "stroke-linejoin":"round", "stroke-dasharray":dashed ? "6 4" : "none"});
    if (n < span / 11) values.forEach((v,i) =>
      svg(graph, "circle", {cx:x(i), cy:y(v), r:2.25, fill:ink}));
  }
  const rule = svg(graph, "line", {y1:top - 9, y2:floor + 5, stroke:"#162d42", "stroke-dasharray":"3 3"});
  const dots = series.map(s => svg(graph, "circle", {r:5, stroke:"white", "stroke-width":2, fill:s.ink}));
  return {
    nearest(px) { return Math.round((n - 1) * (px - left) / span); },
    select(t) {
      rule.setAttribute("x1", x(t));
      rule.setAttribute("x2", x(t));
      dots.forEach((dot,i) => {
        dot.setAttribute("cx", x(t));
        dot.setAttribute("cy", y(series[i].values[t]));
      });
    }
  };
}
