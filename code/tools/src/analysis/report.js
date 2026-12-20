// Data never enters an HTML parser after decoding. Download the embedded JSON
// directly so seeds outside JavaScript's safe integer range retain every digit.
const byId = id => document.getElementById(id);
const records = document.querySelectorAll("script.record");
const runs = Array.from(document.querySelectorAll("script.metadata"), node => JSON.parse(node.textContent));
const slider = byId("step");
let runIndex, meta, record, data, continuous, view, series, chart, t, timer;
const descriptions = {
  Beliefs:["State beliefs", "Each point shows the posterior after the observation at that step."],
  Actions:["Action probabilities", "The policy distribution is recorded before the action is drawn."],
  Goals:["Goal probabilities", "Each decision’s probabilities hold until the next decision."],
  Energy:["Free energy", "Discrete free energy equals complexity minus accuracy. Values are in nats."],
  Tracking:["State tracking", "Solid lines show world states. Dashed lines show order-zero estimates after each update."],
  Controls:["Control signal", "The control computed at this step enters the next world transition."]
};

function append(parent, tag, text = "", cls = "") {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}
function pair(parent, label, value) {
  const row = append(parent, "div", "", "pair");
  append(row, "span", label);
  append(row, "b", value);
}
function table(parent, headers, rows, selected = -1) {
  const grid = append(append(parent, "div", "", "scroll"), "table");
  const header = append(append(grid, "thead"), "tr");
  headers.forEach(name => append(header, "th", name).scope = "col");
  const body = append(grid, "tbody");
  rows.forEach((values, i) => {
    const tr = append(body, "tr", "", i === selected ? "chosen" : "");
    values.forEach(value => append(tr, "td", value));
  });
}
function highlight(group, index) {
  Array.from(byId(group).children).forEach((button,i) => button.setAttribute("aria-pressed", String(i === index)));
}

// Find a concrete step worth inspecting. Break equal scores by earliest time.
function largestError() {
  let peak = -1, index = 0;
  data.actions.forEach((_, step) => {
    const world = data.states[step + 1];
    let error = 0;
    if (continuous) {
      world.forEach((v,i) => {
        error = Math.max(error, Math.abs(data.belief_means[step + 1][i][0] - v));
      });
    } else {
      data.beliefs[step + 1].forEach((v,i) => { error += (v - Number(world === i)) ** 2; });
    }
    if (error > peak) { peak = error; index = step; }
  });
  const label = continuous ? "largest absolute coordinate error" : "highest Brier score";
  const jump = byId("jump");
  jump.textContent = "Go to " + label + " · step " + index + " (" + fmt(peak) + ") →";
  jump.onclick = () => seek(index);
}

function overview() {
  const s = meta.scores;
  const energy = (meta.summary.lower || meta.summary).mean_free_energy;
  const stats = byId("stats");
  stats.replaceChildren();
  function measure(name, value, note) {
    const cell = append(stats, "div");
    append(cell, "div", name, "metric");
    append(cell, "strong", value);
    append(cell, "p", note);
  }
  if (continuous) {
    measure("Tracking RMSE", fmt(s.rmse), "Over all state coordinates");
    measure("Duration", fmt(meta.summary.duration), "Simulated time units");
    measure("Time step", fmt(data.config.dt), "Between world transitions");
  } else {
    measure("Top state correct", percent(s.top_state_accuracy), "Most likely state equals truth");
    measure("Mean confidence", percent(s.mean_confidence), "Mass on the most likely state");
    if (record.lower) measure("Goal match", percent(s.goal_match_rate), meta.summary.decisions + " upper decisions");
    else measure("Brier score", fmt(s.brier_score), "Squared error · 0 is best");
  }
  measure("Mean free energy", fmt(energy), continuous ? "Recorded objective per step" : "Nats per step");
  const panel = byId("diagnostics");
  panel.replaceChildren();
  if (continuous) {
    append(panel, "h2", "Tracking errors");
    table(panel, ["State","Bias","MAE","RMSE"], s.rmse_by_state.map((r,i) =>
      [i, fmt(s.bias_by_state[i]), fmt(s.mae_by_state[i]), fmt(r)]));
    append(panel, "p", "Bias is estimate minus world state. MAE averages absolute error. RMSE gives large errors more weight.");
  } else {
    append(panel, "h2", "Calibration");
    pair(panel, "Mean absolute bin gap", percent(s.calibration.expected_calibration_error));
    table(panel, ["Bin","Steps","Confidence","Correct"], s.calibration.bins.filter(b => b.count).map(b =>
      [Math.round(100*b.low) + "–" + Math.round(100*b.high) + "%", b.count, percent(b.confidence), percent(b.accuracy)]));
    append(panel, "p", "Gap weighted by step count. Bins include the lower edge and omit empty groups. The last includes 100%. Ties use the lowest state index.");
    if (record.lower) {
      append(panel, "h3", "Active goals");
      table(panel, ["Goal", "Decisions", "Steps", "Match"], s.goals.map(g =>
        [g.goal, g.decisions, g.steps, percent(g.match_rate)]));
      append(panel, "p", "A match means the observation scored highest under the current goal, including ties.");
    }
  }
}

function inspectStep() {
  const panel = byId("inspector"), details = byId("details");
  panel.replaceChildren();
  details.replaceChildren();
  byId("time").textContent = "t = " + t;
  if (continuous) {
    pair(panel, "World time", fmt(data.time[t+1]));
    pair(panel, "Free energy", fmt(data.free_energy[t]));
    append(panel, "h3", "Observation");
    data.observations[t].forEach((v,i) => pair(panel, "Sensor " + i, fmt(v)));
    append(panel, "h3", "Next control");
    data.actions[t].forEach((v,i) => pair(panel, "Coordinate " + i, fmt(v)));
    append(details, "h2", "State update");
    table(details, ["State", "Before", "Estimate", "World", "Error"], data.states[t+1].map((v,i) => {
      const estimate = data.belief_means[t+1][i][0];
      return [i, fmt(data.belief_means[t][i][0]), fmt(estimate), fmt(v), fmt(estimate-v)];
    }));
    append(details, "p", "Order-zero belief means before and after the update. The signed error compares the new estimate with the new world state.");
    return;
  }
  const label = (field,i) => indexName(data, field, i);
  const action = data.actions[t], truth = data.states[t+1];
  if (record.lower) {
    let j = 0;
    while (record.decision_steps[j+1] <= t) j++;
    const goal = record.goals[j];
    pair(panel, "Goal " + goal + " · from step " + record.decision_steps[j], percent(record.upper_posteriors[j][goal]));
  }
  pair(panel, "World before", label("states", data.states[t]));
  pair(panel, "Action drawn", label("actions", action) + " · " + percent(data.policy_posteriors[t][action]));
  pair(panel, "Observation", label("observations", data.observations[t]));
  pair(panel, "World after", label("states", truth));
  pair(panel, "Free energy", fmt(data.free_energy[t]) + " nats");
  append(panel, "h3", "Updated state beliefs");
  data.beliefs[t+1].forEach((v,i) => {
    pair(panel, label("states",i) + (truth === i ? " · true" : ""), percent(v));
    const bar = append(append(panel, "div", "", "bar"), "i");
    bar.style.width = (100*v) + "%";
    bar.style.background = color(i);
  });
  append(details, "h2", "Action breakdown");
  table(details, ["Action", "Policy", "Risk", "Ambiguity", "EFE", "Info gain"],
    data.policy_posteriors[t].map((p,i) => [label("actions", i) + (i === action ? " · drawn" : ""), percent(p),
      fmt(data.risk[t][i]), fmt(data.ambiguity[t][i]), fmt(data.efe[t][i]), fmt(data.epistemic[t][i])]), action);
  append(details, "p", "One-step expected free energy (EFE) is risk plus ambiguity, in nats. Information gain is shown separately. The policy can also reflect future steps, priors and exploration.");
  if (view === "Goals") {
    let j = 0;
    while (record.decision_steps[j+1] <= t) j++;
    append(details, "h3", "Upper decision " + j);
    table(details, ["Goal", "Probability"], record.upper_posteriors[j].map((p,i) =>
      [i + (record.goals[j] === i ? " · drawn" : ""), percent(p)]), record.goals[j]);
  }
}

function position(value) {
  t = Math.max(0, Math.min(meta.scores.steps - 1, value));
  slider.value = t;
  byId("position").textContent = t + " / " + slider.max;
  byId("back").disabled = t === 0;
  byId("next").disabled = t === meta.scores.steps - 1;
  chart.select(t);
  inspectStep();
}
function redraw() {
  chart = drawTimeline(byId("graph"), series, view);
  chart.select(t);
}
function changeView(name, i) {
  view = name;
  highlight("views", i);
  byId("chartTitle").textContent = descriptions[name][0];
  const note = continuous && name === "Energy" ? "Recorded continuous objective after each update." : descriptions[name][1];
  byId("chartNote").textContent = note + " Select a step on the chart or use the slider.";
  series = seriesFor(record, name);
  const legend = byId("legend");
  legend.replaceChildren();
  for (const s of series) {
    const key = append(legend, "span", "", "key");
    const marker = append(key, "i");
    marker.style.borderColor = s.ink;
    if (s.dashed) marker.style.borderTopStyle = "dashed";
    append(key, "span", s.name);
  }
  redraw();
  position(t);
}
function choose(i) {
  stopPlayback();
  highlight("runs", i);
  runIndex = i;
  meta = runs[i];
  record = JSON.parse(records[i].textContent);
  data = record.lower || record;
  continuous = meta.scores.kind === "continuous";
  const n = meta.scores.steps;
  byId("metadata").textContent = [meta.scores.kind, n + (n === 1 ? " step" : " steps"), "seed " + meta.seed].join("   ·   ");
  byId("settings").textContent = JSON.stringify(record.lower ? {
    upper:record.upper_config, lower:data.config, decision_steps:record.decision_steps,
    goal_preferences:record.goal_preferences, observation_map:record.observation_map
  } : data.config, null, 2);
  slider.max = n-1;
  slider.disabled = byId("play").disabled = n === 1;
  t = 0;
  overview();
  largestError();
  const views = continuous ? ["Tracking", "Controls", "Energy"] : ["Beliefs", "Actions", "Energy"];
  if (record.lower) views.push("Goals");
  byId("views").replaceChildren();
  views.forEach((name,j) => append(byId("views"), "button", name).onclick = () => changeView(name,j));
  changeView(views[0], 0);
}
function stopPlayback() {
  clearInterval(timer);
  timer = null;
  byId("play").textContent = "▶ Play";
}
function seek(step) {
  stopPlayback();
  position(step);
}
byId("play").onclick = () => {
  if (timer) return stopPlayback();
  if (t === meta.scores.steps - 1) position(0);
  byId("play").textContent = "Ⅱ Pause";
  timer = setInterval(() => {
    position(t+1);
    if (t === meta.scores.steps - 1) stopPlayback();
  }, 420);
};
byId("next").onclick = () => seek(t+1);
byId("back").onclick = () => seek(t-1);
slider.oninput = () => seek(+slider.value);
byId("plot").onclick = e => seek(chart.nearest(e.clientX - byId("graph").getBoundingClientRect().left));
byId("print").onclick = () => { stopPlayback(); window.print(); };
byId("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([records[runIndex].textContent], {type:"application/json"}));
  link.download = meta.scores.kind + "-" + (runIndex+1) + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
};
document.addEventListener("visibilitychange", () => { if (document.hidden) stopPlayback(); });
runs.forEach((run,i) => {
  const button = append(byId("runs"), "button");
  append(button, "span", String(i+1).padStart(2,"0"));
  button.append(document.createTextNode(run.name));
  button.onclick = () => choose(i);
});
choose(0);
new ResizeObserver(redraw).observe(byId("plot"));
