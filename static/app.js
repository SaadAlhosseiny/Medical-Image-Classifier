const $ = (id) => document.getElementById(id);

function showError(id, text) {
  const el = $(id);
  el.textContent = text;
  el.hidden = false;
}

function drawChart(history) {
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const pad = 36;
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px Segoe UI, Tahoma, sans-serif";
  ctx.fillStyle = "#5d7279";
  ctx.strokeStyle = "#d3dde0";
  for (let i = 0; i <= 4; i++) {
    const y = pad / 2 + ((h - pad * 1.5) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad, y);
    ctx.lineTo(w - 10, y);
    ctx.stroke();
    ctx.fillText(((4 - i) * 25) + "%", 2, y + 4);
  }
  const n = history.train_acc.length;
  const line = (values, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = pad + ((w - pad - 10) * i) / Math.max(n - 1, 1);
      const y = pad / 2 + (h - pad * 1.5) * (1 - v);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  line(history.train_acc, "#0d6b73");
  line(history.val_acc, "#e08a1e");
  ctx.fillStyle = "#5d7279";
  ctx.fillText("epoch 1", pad, h - 8);
  ctx.fillText("epoch " + n, w - 60, h - 8);
}

function drawMatrix(classes, matrix) {
  const table = $("matrix");
  let html = "<tr><th></th>" + classes.map((c) => "<th>pred: " + c + "</th>").join("") + "</tr>";
  matrix.forEach((row, i) => {
    html += "<tr><th>true: " + classes[i] + "</th>";
    row.forEach((v, j) => {
      html += "<td" + (i === j ? ' class="diag"' : "") + ">" + v + "</td>";
    });
    html += "</tr>";
  });
  table.innerHTML = html;
}

fetch("/api/info")
  .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
  .then(({ ok, d }) => {
    if (!ok) {
      showError("info-error", d.error);
      return;
    }
    $("acc").textContent = Math.round(d.best_val_acc * 100) + "%";
    $("ntrain").textContent = d.train_size;
    $("nval").textContent = d.val_size;
    drawChart(d.history);
    drawMatrix(d.classes, d.matrix);
  })
  .catch(() => showError("info-error", "Could not reach the server."));

function showResult(results) {
  $("top-label").textContent = results[0].label;
  $("top-prob").textContent = (results[0].prob * 100).toFixed(1) + "% confidence";
  $("bars").innerHTML = results
    .map(
      (r) =>
        '<div class="bar"><div class="name"><span>' + r.label + "</span><span>" +
        (r.prob * 100).toFixed(1) + '%</span></div><div class="track"><div class="fill" style="width:' +
        r.prob * 100 + '%"></div></div></div>'
    )
    .join("");
  $("result").hidden = false;
}

function predict(file) {
  if (!file) return;
  $("error").hidden = true;
  $("result").hidden = true;
  $("preview").src = URL.createObjectURL(file);
  $("preview").hidden = false;
  $("hint").hidden = true;
  const body = new FormData();
  body.append("image", file);
  fetch("/api/predict", { method: "POST", body })
    .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
    .then(({ ok, d }) => {
      if (!ok) showError("error", d.error);
      else showResult(d.results);
    })
    .catch(() => showError("error", "Could not reach the server."));
}

$("file").addEventListener("change", (e) => predict(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.add("over");
  })
);
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => {
    e.preventDefault();
    drop.classList.remove("over");
  })
);
drop.addEventListener("drop", (e) => predict(e.dataTransfer.files[0]));
