const $ = s => document.querySelector(s);
const [AGE, ADM, FEE, DEB, SCH, ENR, APP, GRD, NOE] = FEATURES;
const HINT = {[FEE]: "Yes / No (1 or 0)", [DEB]: "Yes / No (1 or 0)", [SCH]: "Yes / No (1 or 0)", [AGE]: "Number, age in years",
  [ADM]: "Number, 0 to 200", [ENR]: "Whole number", [APP]: "Whole number, not more than enrolled",
  [GRD]: "Number, 0 to 20", [NOE]: "Whole number, not more than enrolled"};
const Q = [
  [FEE, "Are the student’s tuition fees fully paid?", "yn", "Choose No if any fees are due."],
  [DEB, "Does the student owe money to the institution?", "yn"],
  [SCH, "Does the student hold a scholarship?", "yn"],
  [AGE, "How old was the student when they enrolled?", "n", "e.g. 19", 15, 80],
  [ADM, "What was the student’s admission grade?", "n", "Scale 0 to 200, e.g. 125", 0, 200],
  [ENR, "How many subjects did the student enrol in during the 1st semester?", "n", "e.g. 6", 0, 30],
  [APP, "How many of those subjects did the student pass?", "n", "e.g. 5", 0, 30],
  [GRD, "What was the student’s average grade in the 1st semester?", "n", "Scale 0 to 20, e.g. 12.5", 0, 20],
  [NOE, "For how many subjects did the student skip every exam?", "n", "Enter 0 if none", 0, 30]];
const RISK = {"Low risk": "gr", "Medium risk": "en", "High risk": "dr"};
const COL = {Dropout: "dr", Enrolled: "en", Graduate: "gr"};
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));

/* ---- one student, one question at a time ---- */
let step = 0, A = {};
function show() {
  $("#res").hidden = true; $("#wiz").hidden = false;
  const [k, q, t, h, mn, mx] = Q[step];
  $("#wiz").innerHTML = `<div class="prog"><i style="width:${step / Q.length * 100}%"></i></div>
  <div class="mu sm" style="margin-top:8px">Question ${step + 1} of ${Q.length}</div><div class="q">${q}</div>
  ${t === "yn" ? `<div class="mu sm">${h || ""}</div><div class="yn"><button data-v="1">Yes</button><button data-v="0">No</button></div>`
    : `<div class="mu sm">${h}</div><input type="number" id="in" inputmode="decimal" step="any" min="${mn}" max="${mx}" value="${A[k] ?? ""}"><div class="mu sm" id="bk" style="margin-top:6px"></div>`}
  <div class="err" id="err"></div>
  <div class="nav">${step ? `<button id="bk2">Back</button>` : ""}${t === "yn" ? "" : `<button class="pri" id="nx">${step === Q.length - 1 ? "Get result" : "Next"}</button>`}</div>`;
  if (t === "yn") {
    document.querySelectorAll(".yn button").forEach(b => {
      if (A[k] === +b.dataset.v) b.classList.add("on");
      b.onclick = () => { A[k] = +b.dataset.v; next(); };
    });
  } else {
    const i = $("#in"); i.focus();
    i.onkeydown = e => { if (e.key === "Enter") $("#nx").click(); };
    if (k === APP) {
      const u = () => { const b = A[ENR] - i.value; $("#bk").textContent = i.value !== "" && b >= 0 ? `Backlogs (failed or pending subjects): ${b}` : ""; };
      i.oninput = u; u();
    }
    $("#nx").onclick = () => {
      const n = parseFloat(i.value), e = $("#err");
      if (isNaN(n) || n < mn || n > mx) { e.textContent = `Please enter a number from ${mn} to ${mx}.`; return; }
      if (k === APP && n > A[ENR]) { e.textContent = "Passed subjects cannot be more than enrolled subjects."; return; }
      if (k === NOE && n > A[ENR]) { e.textContent = "This cannot be more than enrolled subjects."; return; }
      A[k] = n; next();
    };
  }
  if (step) $("#bk2").onclick = () => { step--; show(); };
}
function next() { step < Q.length - 1 ? (step++, show()) : result(); }
async function result() {
  $("#wiz").hidden = true; const r = $("#res"); r.hidden = false;
  r.innerHTML = `<p class="mu">Calculating…</p>`;
  try {
    const res = await fetch("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(A)});
    const d = await res.json();
    if (!res.ok) throw d.error;
    const rc = RISK[d.risk];
    r.innerHTML = `<div class="mu sm">Estimated chance of dropping out</div><div class="pct" style="color:var(--${rc})">${Math.round(d.dropout_percent)}%</div>
    <span class="badge ${rc}">${d.risk}</span><p class="mu sm">Most likely outcome: <b>${d.outcome}</b>. Backlogs: ${d.backlogs}.</p>
    ${Object.entries(d.probabilities).map(([n, p]) => `<div class="bar"><i>${n}</i><div><u class="${COL[n]}" style="width:${p}%"></u></div><em>${Math.round(p)}%</em></div>`).join("")}
    <div class="nav"><button id="bk3">Change answers</button><button class="pri" id="again">New student</button></div>`;
  } catch (e) {
    r.innerHTML = `<div class="err">${esc(typeof e === "string" ? e : "Something went wrong. Please try again.")}</div><div class="nav"><button id="bk3">Change answers</button><button class="pri" id="again">New student</button></div>`;
  }
  $("#bk3").onclick = () => { step = Q.length - 1; show(); };
  $("#again").onclick = () => { A = {}; step = 0; show(); };
}

/* ---- many students: upload a file ---- */
let FILE = null, DATA = null, sortRisk = true;
function draw() {
  const d = DATA, hasId = d.has_id;
  let L = [...d.rows];
  if (sortRisk) L.sort((a, b) => (b.percent ?? -1) - (a.percent ?? -1));
  const bad = d.total - d.scored;
  $("#out").hidden = false;
  $("#out").innerHTML = `<div class="sum"><div><b style="color:var(--dr)">${d.counts["High risk"]}</b><span class="sm mu">High risk</span></div><div><b style="color:var(--en)">${d.counts["Medium risk"]}</b><span class="sm mu">Medium</span></div><div><b style="color:var(--gr)">${d.counts["Low risk"]}</b><span class="sm mu">Low</span></div></div>
  <p class="sm mu" style="margin:0">${d.scored} of ${d.total} students scored.${d.average !== null ? ` Average dropout chance: <b>${Math.round(d.average)}%</b>.` : ""}${bad ? ` ${bad} ${bad > 1 ? "rows" : "row"} had missing or invalid values.` : ""}</p>
  <div class="nav"><button id="srt">${sortRisk ? "Sorted: highest risk first" : "Sorted: file order"} (tap to switch)</button><button class="pri" id="dl">Download results (CSV)</button></div>
  <div class="tw"><table><tr><th>Row</th>${hasId ? "<th>ID</th>" : ""}<th>Dropout %</th><th>Risk</th><th>Outcome</th><th>Backlogs</th></tr>
  ${L.map(r => r.percent === null
    ? `<tr><td>${r.row}</td>${hasId ? `<td>${esc(r.id)}</td>` : ""}<td colspan="4" class="mu">Check this row’s values</td></tr>`
    : `<tr><td>${r.row}</td>${hasId ? `<td>${esc(r.id)}</td>` : ""}<td><b>${Math.round(r.percent)}%</b></td><td><span class="badge ${RISK[r.risk]}">${r.risk.split(" ")[0]}</span></td><td>${r.outcome}</td><td>${r.backlogs}</td></tr>`).join("")}</table></div>
  ${d.truncated ? `<p class="sm mu">The table shows the first 2,000 rows. The downloaded file has every row.</p>` : ""}`;
  $("#srt").onclick = () => { sortRisk = !sortRisk; draw(); };
  $("#dl").onclick = async () => {
    const fd = new FormData(); fd.append("file", FILE);
    const res = await fetch("/api/batch.csv", {method: "POST", body: fd});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(await res.blob()); a.download = "dropout_results.csv"; a.click();
  };
}
$("#file").onchange = async e => {
  FILE = e.target.files[0]; $("#ferr").textContent = ""; $("#out").hidden = true;
  if (!FILE) return;
  $("#ferr").textContent = "Calculating…";
  try {
    const fd = new FormData(); fd.append("file", FILE);
    const res = await fetch("/api/batch", {method: "POST", body: fd});
    const d = await res.json();
    if (!res.ok) throw d.error;
    DATA = d; $("#ferr").textContent = ""; draw();
  } catch (x) { $("#ferr").textContent = typeof x === "string" ? x : "Something went wrong. Please try again."; }
};

/* ---- tabs and setup ---- */
function tab(n) { $("#v1").hidden = n !== 1; $("#v2").hidden = n !== 2; $("#t1").classList.toggle("on", n === 1); $("#t2").classList.toggle("on", n === 2); }
$("#t1").onclick = () => tab(1); $("#t2").onclick = () => tab(2);
$("#cols").innerHTML = FEATURES.map(k => `<li><code>${k}</code> <span class="mu">${HINT[k]}</span></li>`).join("");
$("#hdr").textContent = FEATURES.join(",");
show();
