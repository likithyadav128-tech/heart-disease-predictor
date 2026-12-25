let streamlitConnected = false;
let worker = null;
const q = (s) => document.querySelector(s),
  pages = [
    "Overview",
    "Risk Assessment",
    "Data Insights",
    "Model Analytics",
    "Risk History",
  ],
  slugs = [
    "overview",
    "risk-assessment",
    "data-insights",
    "model-analytics",
    "risk-history",
  ],
  W = q("#workspace"),
  modal = q("#info");
const btn = (label, fn, solid = false) =>
    '<button class="btn ' +
    (solid ? "solid" : "") +
    '" onclick="' +
    fn +
    '">' +
    label +
    "</button>",
  acts = (...a) => '<div class="actions">' + a.join("") + "</div>",
  panel = (html, c = "") =>
    '<section class="panel ' + c + '">' + html + "</section>",
  two = (a, b, even = false) =>
    '<div class="two ' +
    (even ? "even" : "") +
    '">' +
    panel(a) +
    panel(b, "sidepanel") +
    "</div>",
  note = (s) => '<div class="notice">' + s + "</div>",
  rows = (a) =>
    a
      .map(
        ([k, v]) =>
          '<div class="metric"><span>' + k + "</span><b>" + v + "</b></div>",
      )
      .join(""),
  table = (h, d) =>
    '<div class="scroll"><table><thead><tr>' +
    h.map((x) => "<th>" + x + "</th>").join("") +
    "</tr></thead><tbody>" +
    d
      .map(
        (r) => "<tr>" + r.map((x) => "<td>" + x + "</td>").join("") + "</tr>",
      )
      .join("") +
    "</tbody></table></div>",
  tabs = (labels, idx, fn) =>
    '<div class="tabs">' +
    labels
      .map(
        (x, i) =>
          '<button aria-pressed="' +
          (i === idx) +
          '" class="' +
          (i === idx ? "active" : "") +
          '" onclick="' +
          fn +
          "(" +
          i +
          ')">' +
          x +
          "</button>",
      )
      .join("") +
    "</div>",
  pop = (html) => {
    q("#details").innerHTML = html;
    if (!modal.open) modal.showModal();
    modal.scrollTop = 0;
  },
  bar = (a, b = 0) =>
    '<div class="bar"><i style="width:' +
    a +
    '%"></i><i style="width:' +
    b +
    '%"></i></div>',
  heart = '<img class="miniheart" src="heart.png" alt="">';
const F = [
  ["Age (years)", 20, 80, 54],
  ["Sex", ["Female", "Male"]],
  [
    "Chest pain type",
    ["Non-anginal pain", "Typical angina", "Atypical angina", "Asymptomatic"],
  ],
  ["Resting blood pressure (mmHg)", 80, 200, 130],
  ["Cholesterol (mg/dL)", 100, 600, 200],
  ["Fasting blood sugar above 120 mg/dL", ["No", "Yes"]],
  ["Resting ECG", ["Normal", "LVH", "ST abnormality"]],
  ["Maximum heart rate (bpm)", 60, 202, 140],
  ["Exercise-induced angina", ["No", "Yes"]],
  ["Oldpeak (ST depression)", -2.6, 6.2, 0],
  ["ST slope", ["Upsloping", "Flat", "Downsloping"]],
];
const options = (a) => a.map((x) => "<option>" + x + "</option>").join(""),
  sample = F.map((f) => String(f[3] ?? f[1][0])),
  head =
    "Age,Sex,ChestPainType,RestingBP,Cholesterol,FastingBS,RestingECG,MaxHR,ExerciseAngina,Oldpeak,ST_Slope",
  csvSample =
    head +
    "\n54,F,NAP,130,200,0,Normal,140,N,0,Up\n65,M,ASY,160,290,1,LVH,105,Y,3,Flat";
let visits = [],
  seq = 0,
  model = 0,
  values = F.map(() => ""),
  mode = 0;
function go(i) {
  if (location.hash === "#" + slugs[i]) render();
  else location.hash = slugs[i];
}
function render() {
  let i = Math.max(0, slugs.indexOf(location.hash.slice(1)));
  document.body.classList.toggle("inner", !!i);
  q("#overview").hidden = !!i;
  q("#nav").innerHTML = pages
    .map(
      (x, j) =>
        "<button " +
        (i === j ? 'class="active" aria-current="page"' : "") +
        ' onclick="go(' +
        j +
        ')">' +
        x +
        "</button>",
    )
    .join("");
  document.title = pages[i] + " | HeartSense AI";
  W.innerHTML = "";
  if (i) {
    W.innerHTML =
      '<div class="title reveal"><div class="cap">HeartSense AI · Research dashboard</div><h1>' +
      pages[i] +
      "</h1><p>" +
      [
        "",
        "Choose an input method and review all 11 clinical features. Use fictional data only.",
        "Explore the 918 records used in this project.",
        "Compare six classifiers on the project’s test set.",
        "Assessments stay in this browser session until you reload or clear them.",
      ][i] +
      '</p></div><div id="bodyarea"></div>';
    [null, risk, insights, analytics, historyPage][i](0);
  }
  window.scrollTo(0, 0);
}
function risk(m = 0) {
  mode = m;
  let picker =
      '<label>Prediction model<select id="model" onchange="model=this.selectedIndex">' +
      options(models.map((r) => r[0])) +
      "</select></label>",
    content = "";
  if (m === 0) {
    let fields = F.map(
      ([k, a, b, v], i) =>
        "<label>" +
        k +
        (Array.isArray(a)
          ? '<select required id="f' +
            i +
            '"><option value="">Select</option>' +
            options(a) +
            "</select>"
          : '<input type="number" required id="f' +
            i +
            '" min="' +
            a +
            '" max="' +
            b +
            '" step="' +
            (i === 9 ? 0.1 : 1) +
            '" placeholder="' +
            a +
            " to " +
            b +
            '">') +
        "</label>",
    );
    let group = (name, a, b) =>
      "<h3>" +
      name +
      '</h3><div class="fields">' +
      fields.slice(a, b).join("") +
      "</div>";
    content = two(
      '<div class="row"><h2>Clinical details</h2><button class="green" onclick="values=sample.slice();risk()">Load low-risk example</button><button class="red" onclick="values=highCase.slice();risk()">Load high-risk example</button></div><form id="manual">' +
        group("Patient profile", 0, 3) +
        group("Vitals and laboratory results", 3, 6) +
        group("ECG and exercise test", 6, 11) +
        '<div class="actions"><button class="btn solid">Assess risk</button><button type="button" class="btn" onclick="values=F.map(()=>\'\');risk()">Clear fields</button></div></form>',
      heart +
        "<h2>Assessment result</h2>" +
        picker +
        note(
          "For educational use only. This model cannot diagnose or exclude heart disease.",
        ) +
        "<p>View the model score, feature contributions and printable report.</p>" +
        acts(
          btn("Assess risk", "q('#manual').requestSubmit()", true),
          btn("View risk history", "go(4)"),
        ),
    );
  }
  if (m === 1)
    content = two(
      "<h2>Batch CSV</h2><p>Upload a CSV with one case per row. Use de-identified research data only.</p>" +
        btn(
          "Download CSV template",
          "download(csvSample,'heart-template.csv')",
        ) +
        '<div class="drop"><label>Select a CSV file<input type="file" accept=".csv" onchange="checkCSV(this)"></label></div><div id="batch" aria-live="polite"></div>' +
        btn("Analyze two examples", "batchDemo()", true),
      "<h2>Batch settings</h2>" +
        picker +
        note(
          "Use the template with comma-separated values. Maximum 2 MB and 2,000 rows.",
        ) +
        '<h3>Required columns</h3><p style="overflow-wrap:anywhere">' +
        head.split(",").join(" · ") +
        "</p>",
    );
  if (m === 2 && !streamlitConnected)
    content = panel("<h2>Report review</h2><p>PDF and image extraction requires the Python app. Enter the values manually or import a CSV in this version.</p>" + acts(btn("Enter values", "risk(0)", true), btn("Import CSV", "risk(1)")));
  if (m === 2 && streamlitConnected)
    content = two(
      '<h2>Report review</h2><p>Use a de-identified research report only. The server extracts fields for your review.</p><div class="drop"><label>PDF, PNG or JPEG · up to 5 MB<input type="file" id="file" accept=".pdf,.png,.jpg,.jpeg"></label></div>' +
        btn("Extract fields", "readReport()", true),
      "<h2>Verify before assessment</h2>" +
        picker +
        note(
          "Check every extracted value. Missing values stay blank. Scanned PDFs use OCR on up to five pages.",
        ),
    );
  q("#bodyarea").innerHTML =
    tabs(["Manual entry", "Batch CSV", "Upload report"], m, "risk") + content;
  if (q("#model")) q("#model").selectedIndex = model;
  if (!m) {
    F.forEach((_, i) => {
      let el = q("#f" + i);
      el.value = values[i];
      el.oninput = () => (values[i] = el.value);
    });
    q("#manual").onsubmit = (e) => {
      e.preventDefault();
      send("single", encodeForm());
    };
  }
}
function download(text, name) {
  let a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
const picture = (name, file) =>
  panel(
    "<h2>" +
      name +
      '</h2><img class="chartpic" alt="' +
      name +
      ' from project analysis" src="' +
      file +
      '.png">',
  );
function insights(n = 0) {
  q("#bodyarea").innerHTML =
    tabs(
      ["Distributions", "Correlations", "Clinical comparisons"],
      n,
      "insights",
    ) +
    (n === 1
      ? picture("Feature correlations", "03_correlation_heatmap")
      : n === 2
        ? picture("Clinical features by outcome", "04_boxplots")
        : two(
            '<div class="row"><h2>Outcomes by group</h2><select aria-label="Group records" onchange="distribution(this.value)">' +
              Object.keys(stats)
                .map(
                  (k, i) =>
                    '<option value="' +
                    k +
                    '">' +
                    [
                      "Age group",
                      "Sex",
                      "Chest pain type",
                      "Exercise angina",
                      "Resting ECG",
                    ][i] +
                    "</option>",
                )
                .join("") +
              '</select></div><p><span class="dot"></span>Disease &nbsp; <span class="dot blue"></span>No disease</p><div id="dist"></div>',
            '<h2>Recorded outcomes</h2><div class="ringchart"><div><b>918</b>records</div></div>' +
              rows([
                ["Disease", "508 · 55.34%"],
                ["No disease", "410 · 44.66%"],
              ]) +
              "<p>These counts describe the project dataset.</p>",
          ));
  if (!n) distribution("Age");
}
function distribution(k) {
  let data = Object.entries(stats[k]),
    max = Math.max(...data.map(([x, [a, b]]) => a + b)),
    labels = {
      F: "Female",
      M: "Male",
      Y: "Yes",
      N: "No",
      NAP: "Non-anginal pain",
      ASY: "Asymptomatic",
      ATA: "Atypical angina",
      TA: "Typical angina",
    };
  q("#dist").innerHTML = data
    .map(
      ([x, [a, b]]) =>
        '<div class="chartrow"><span>' +
        (labels[x] || x) +
        "</span><strong>" +
        b +
        " disease · " +
        a +
        " no disease</strong></div>" +
        bar((b * 100) / max, (a * 100) / max),
    )
    .join("");
}
const metrics = ["Accuracy", "Precision", "Recall", "F1 score", "ROC-AUC"],
  fmt = (x, i) => (i === 4 ? x : (100 * x).toFixed(2) + "%");
function analytics(n = 0) {
  q("#bodyarea").innerHTML =
    tabs(
      ["Performance", "ROC curves", "Feature importance", "Confusion matrix"],
      n,
      "analytics",
    ) +
    (n === 1
      ? picture("ROC curves from the project", "10_roc_comparison")
      : n === 2
        ? picture(
            "Random Forest feature importance",
            "12_rf_feature_importance",
          )
        : n === 3
          ? panel(
              '<h2>Voting Ensemble</h2><p>184 test records. Counts reconstructed from the reported metrics and test labels.</p><div class="matrix">' +
                [
                  "True negatives",
                  "False positives",
                  "False negatives",
                  "True positives",
                ]
                  .map(
                    (x, i) =>
                      "<div>" + x + "<b>" + [75, 7, 6, 96][i] + "</b></div>",
                  )
                  .join("") +
                "</div>",
            )
          : two(
              '<div class="row"><h2>Model comparison</h2><select aria-label="Evaluation metric" onchange="compare(this.selectedIndex)">' +
                options(metrics) +
                '</select></div><div id="comparison"></div>',
              "<h2>Voting Ensemble</h2><p>Weighted predictions from Gradient Boosting, Extra Trees and KNN.</p>" +
                rows(metrics.map((x, i) => [x, fmt(models[0][i + 1], i)])) +
                acts(btn("Risk Assessment", "go(1)", true)),
            ) +
            panel(
              "<h2>Test set results</h2>" +
                table(
                  ["Model", ...metrics],
                  models.map(([x, ...a]) => [x, ...a.map(fmt)]),
                ),
              "wide",
            ));
  if (!n) compare(0);
}
function compare(i) {
  q("#comparison").innerHTML = [...models]
    .sort((a, b) => b[i + 1] - a[i + 1])
    .map(
      (r) =>
        '<div class="chartrow"><span>' +
        r[0] +
        "</span><strong>" +
        fmt(r[i + 1], i) +
        "</strong></div>" +
        bar(100 * r[i + 1]),
    )
    .join("");
}
let currentPage = slugs.indexOf(location.hash.slice(1));
window.addEventListener("hashchange", () => {
  const next = slugs.indexOf(location.hash.slice(1));
  document.documentElement.style.setProperty("--travel", next < currentPage ? "-54px" : "54px");
  currentPage = next;
  if (document.startViewTransition && !document.body.classList.contains("paused")) {
    document.startViewTransition(render);
  } else render();
});

q(".logo").onclick = () => go(0);
render();
const highCase = [
  "65",
  "Male",
  "Asymptomatic",
  "160",
  "290",
  "Yes",
  "LVH",
  "105",
  "Yes",
  "3",
  "Flat",
];
const codes = {
  1: ["F", "M"],
  2: ["NAP", "TA", "ATA", "ASY"],
  5: [0, 1],
  6: ["Normal", "LVH", "ST"],
  8: ["N", "Y"],
  10: ["Up", "Flat", "Down"],
};
function encodeForm() {
  return values.map((v, i) =>
    codes[i] ? codes[i][F[i][1].indexOf(v)] : Number(v),
  );
}
let pending = null,
  latest = null,
  batchRows = [];
const typeOf = (r) => (r.high ? "high" : "low"),
  labelOf = (r) => (r.high ? "High Risk" : "Low Risk");
const badge = (r) =>
  '<span class="riskbadge ' +
  typeOf(r) +
  '">' +
  (r.high ? "⚠ " : "✓ ") +
  labelOf(r) +
  "</span>";
function post(type, payload) {
  parent.postMessage(
    { isStreamlitMessage: true, type: "streamlit:" + type, ...payload },
    "*",
  );
}
// Only the active request may update the dialog. Dismissing it releases
// the form immediately, even if the server is still completing the old job.
function releaseRequest() {
  if (!pending) return;
  clearTimeout(pending.timer);
  if (pending.local && worker) {
    worker.terminate();
    worker = null;
  }
  pending = null;
}
modal.addEventListener("close", () => {
  if (!modal.open) {
    releaseRequest();
    delete modal.dataset.risk;
  }
});
function send(kind, data, report = null, save = false) {
  if (pending && modal.open) return;
  releaseRequest();
  const id = crypto.randomUUID();
  const modelName = report?.model ?? models[model][0];
  const timeout = kind === "single" ? 20000 : 90000;
  const timer = setTimeout(() => {
    if (pending?.id !== id) return;
    if (pending.local) {
      releaseRequest();
      pop("<h2>Model unavailable</h2><p>Check that the complete ui folder is deployed, then reload the page.</p>");
      return;
    }
    // Continue listening. A cold server may still deliver the matching result.
    pop('<h2>Still waiting for the server</h2>' +
        '<p role="status">A late result will appear here automatically.</p>' +
        (kind === "single" ? '<p>Check your Streamlit connection or close this window to retry.</p>' : '') +
        btn("Close", "modal.close()"));
  }, timeout);
  pending = { id, kind, data, report, save, timer };
  const title = kind === "report" ? "Reading report"
    : kind === "explain" ? "Calculating SHAP contributions" : "Analyzing inputs";
  pop("<h2>" + title + '</h2><p role="status">Processing your request…</p>');
  const request = {id, kind, model: modelName, data};
  if (streamlitConnected && kind !== "explain") {
    post("setComponentValue", {value: request, dataType: "json"});
    return;
  }
  pending.local = true;
  try {
    if (!worker) worker = new Worker("./inference.js?v=5");
    worker.onmessage = event => deliver(event.data);
    worker.onerror = () => {
      worker?.terminate();
      worker = null;
      deliver({id, error:"Cannot start the model. Check that inference.js was deployed."});
    };
    worker.postMessage(request);
  } catch {
    deliver({id, error:"Open the site through Cloudflare Pages or a local web server."});
  }
}
window.addEventListener("message", (e) => {
  if (window === parent || e.source !== parent || e.data?.type !== "streamlit:render") return;
  streamlitConnected = true;
  deliver(e.data.args.reply);
});
function deliver(reply) {
  if (!pending || reply?.id !== pending.id || !modal.open) return;
  pending.local = false; // Keep the loaded model for later requests.
  const {kind, data, report, save} = pending;
  releaseRequest();
  if (reply.error) {
    pop('<h2>Check your inputs</h2><p id="err"></p>');
    q("#err").textContent = reply.error;
    return;
  }
  if (kind === "single") {
    latest = { ...reply.result, inputs: data };
    result(latest, true);
    return;
  }
  if (kind === "explain") {
    if (reply.result.score !== report.score || reply.result.high !== report.high) {
      pop("<p>The browser and server models disagree. Explanation withheld.</p>");
      return;
    }
    Object.assign(report, reply.result);
    result(report, save);
    return;
  }
  modal.close();
  if (location.hash !== "#risk-assessment") go(1);
  if (kind === "batch") {
    risk(1);
    batchRows = reply.result;
    displayBatch();
    return;
  }
  values = reply.result.map((v, i) =>
    v == null ? "" : codes[i] ? F[i][1][codes[i].indexOf(v)] || "" : String(v),
  );
  risk();
  window.scrollTo(0, 0);
  pop(
    "<h2>Review report fields</h2><p>" +
      values.filter(Boolean).length +
      " of 11 inputs found. Verify the values and fill any gaps before assessment.</p>" +
      btn("Review inputs", "modal.close()", true),
  );
}
if (window.parent !== window) {
  post("componentReady", { apiVersion: 1 });
  post("setFrameHeight", { height: 900 });
}
async function readReport() {
  const f = q("#file").files[0];
  if (!f || f.size > 5000000)
    return pop("<p>Choose a PDF or image up to 5 MB.</p>");
  const reader = new FileReader();
  reader.onload = () => send("report", reader.result.split(",")[1]);
  reader.readAsDataURL(f);
}
async function checkCSV(el) {
  const f = el.files[0];
  if (!f) return;
  if (f.size > 2000000) return pop("<p>Choose a CSV up to 2 MB.</p>");
  send("batch", await f.text());
}
function batchDemo() {
  send("batch", csvSample);
}
function displayBatch() {
  const high = batchRows.filter((r) => r.high).length;
  q("#batch").innerHTML =
    "<h3>" +
    batchRows[0].model +
    '</h3><p><span class="green">' +
    (batchRows.length - high) +
    ' Low Risk</span> · <span class="red">' +
    high +
    " High Risk</span></p>" +
    table(
      ["Row", "Classification", "Model score", "Details"],
      batchRows.map((r, i) => [i + 1, badge(r), r.score + "%", r.inputs ? btn("Report","result(batchRows["+i+"],false)") : "—"]),
    ) +
    acts(btn("Export results CSV", "exportRows(batchRows)"));
}
function exportRows(data) {
  download(
    "Row,Model,Classification,Score (%)\n" +
      data
        .map((r, i) => [r.id || i + 1, r.model, labelOf(r), r.score].join(","))
        .join("\n"),
    "heartsense-results.csv",
  );
}
function explainScore(r) {
  const scale = Math.max(.01, Math.abs(r.effects[0].value));
  const describe = ({i,median,value}) => {
    const [label,choices] = F[i];
    const input = r.inputs[i];
    const display = codes[i] ? choices[codes[i].indexOf(input)] : input;
    const comparison = median === null ? "" :
      " · " + (input > median ? "Above" : input < median ? "Below" : "At") + " median (" + median + ")";
    const direction = Math.abs(value)<.005 ? "Neutral" : value>0 ? "Raised" : "Lowered";
    const amount = Math.abs(value).toFixed(2);
    return {label, display, comparison, direction, amount};
  };
  const main = r.effects.find(e=>Math.abs(e.value)>=.005 && (e.value>0)===r.high);
  let summary = "";
  if (main) {
    const {label,display,direction,amount}=describe(main);
    summary = `<p><b>${label} · ${display}</b> was the strongest factor pushing toward this result. It ${direction.toLowerCase()} the score by about ${amount} percentage points.</p>`;
  }
  const list=r.effects.map(e=>{
    const {label,display,comparison,direction,amount}=describe(e);
    return `<div class="factor"><div><b>${label}</b><span>${display}${comparison}</span></div>
      <strong class="${direction}">${direction} ${amount} pp</strong>
      <div class="axis"><i class="${direction}" style="width:${49*Math.abs(e.value)/scale}%"></i></div></div>`;
  }).join("");
  return `<h3>Why ${labelOf(r).toLowerCase()}?</h3>
    <p>The score started at a reference average of ${r.baseline.toFixed(2)}%. Together, these inputs brought it to ${r.score.toFixed(2)}%. Scores above 50% are classified as high risk.</p>
    ${summary}<h3>SHAP breakdown · 11 inputs</h3>
    <small>Bars show how much each input shifted the score in percentage points (pp). Medians are from the training data, not medical limits.</small>
    ${list}<small>Estimated using paired SHAP permutations across ${r.count} reference records. These effects explain the model’s output and do not establish causes. Values are rounded.</small>`;
}
function result(r, save) {
  if (!r.effects?.length) return send("explain",r.inputs,r,save);
  modal.dataset.risk = typeOf(r);
  pop(`<div class="report ${typeOf(r)}"><div class="riskHead">
    ${badge(r)}
    <div class="heartStage" aria-hidden="true"><div class="track"></div>
      <div class="traveller"><img src="heart.png" alt=""></div>
    </div>
    <strong class="riskNumber">${r.score.toFixed(2)}%</strong>
    <div>Model risk score · ${r.model}</div></div>
    ${note("Educational model score only. This is not a diagnosis or a personal probability of future disease.")}
    ${explainScore(r)}
    ${acts(save ? btn("Save to history", "saveVisit()", true) : "",btn("Print / Save PDF", "window.print()"))}</div>`);
}
function saveVisit() {
  visits.push({ ...latest, id: ++seq });
  modal.close();
  go(4);
}
function historyPage() {
  q("#bodyarea").innerHTML = two(
    "<h2>Visit history</h2>" +
      (visits.length
        ? visits
            .map(
              (v) =>
                '<div class="metric"><span>Visit ' +
                v.id +
                "<br><small>" +
                v.model +
                "</small></span>" +
                badge(v) +
                btn("Report", "openVisit(" + v.id + ")") +
                "</div>",
            )
            .join("") +
          acts(
            btn("Export history CSV", "exportRows(visits)"),
            btn("Clear history", "clearAsk()"),
          )
        : "<p>No visits saved yet. Save a report from Risk Assessment to see it here.</p>"),
    "<h2>Score by visit</h2>" +
      visits
        .map(
          (v) =>
            '<div class="' +
            typeOf(v) +
            '"><div class="chartrow"><span>Visit ' +
            v.id +
            " · " +
            labelOf(v) +
            "</span><strong>" +
            v.score +
            "%</strong></div>" +
            bar(v.score) +
            "</div>",
        )
        .join("") +
      acts(btn("New assessment", "go(1)", true)),
  );
}
function openVisit(id) {
  result(
    visits.find((x) => x.id === id),
    false,
  );
}
function clearAsk() {
  pop(
    "<h2>Clear history?</h2><p>All saved visits in this session will be removed.</p>" +
      acts(
        btn("Cancel", "modal.close()"),
        btn("Clear visits", "visits=[];modal.close();historyPage()", true),
      ),
  );
}
