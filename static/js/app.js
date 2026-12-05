// FaceTrack dashboard - vanilla JS, no build step.
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const today = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD in local time

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

function toast(msg, kind = "") {
  const t = $("#toast");
  t.textContent = msg;
  t.className = `toast show ${kind}`;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.className = "toast"), 3500);
}

// ------------------------------------------------------------------ tabs
const loaders = { dashboard: loadDashboard, people: loadPeople, attendance: loadAttendance };
$("#tabs").addEventListener("click", (e) => {
  const name = e.target.dataset?.tab;
  if (!name) return;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b === e.target));
  document.querySelectorAll(".tab").forEach((s) => s.classList.toggle("active", s.id === `tab-${name}`));
  if (name !== "live") stopLive();
  if (name !== "register") stopCamera(regCam);
  loaders[name]?.();
});

// ------------------------------------------------------------------ camera helpers
async function startCamera(video) {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
  video.srcObject = stream;
  await new Promise((r) => (video.onloadedmetadata = r));
  return stream;
}
function stopCamera(video) {
  video.srcObject?.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
}
function grabFrame(video, quality = 0.85) {
  const c = document.createElement("canvas");
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext("2d").drawImage(video, 0, 0);
  return new Promise((r) => c.toBlob(r, "image/jpeg", quality));
}

// ------------------------------------------------------------------ dashboard
async function loadDashboard() {
  try {
    const [s, h, rows] = await Promise.all([api("/api/stats"), api("/api/health"), api("/api/attendance")]);
    $("#stat-people").textContent = s.total_people;
    $("#stat-present").textContent = s.present_today;
    $("#stat-rate").textContent = `${Math.round(s.attendance_rate * 100)}%`;
    $("#stat-emb").textContent = h.embeddings;
    const max = Math.max(1, ...s.last_7_days.map((d) => d.count));
    $("#chart").innerHTML = s.last_7_days.map((d) => {
      const label = new Date(d.day + "T00:00").toLocaleDateString(undefined, { weekday: "short", day: "numeric" });
      return `<div class="bar"><span class="n">${d.count}</span><div class="fill" style="height:${(d.count / max) * 100}%"></div><span class="d">${label}</span></div>`;
    }).join("");
    $("#today-body").innerHTML = rows.length
      ? rows.map((r) => `<tr><td>${esc(r.name)}</td><td>${esc(r.employee_id)}</td><td>${esc(r.department)}</td><td>${r.first_seen.slice(11)}</td></tr>`).join("")
      : `<tr><td colspan="4" class="empty">No check-ins yet today</td></tr>`;
  } catch (e) { toast(`Dashboard: ${e.message}`, "error"); }
}

// ------------------------------------------------------------------ live recognition
const liveVideo = $("#live-video"), overlay = $("#live-overlay");
let liveOn = false, lastEvent = {};

$("#live-toggle").onclick = async () => (liveOn ? stopLive() : startLive());

async function startLive() {
  try { await startCamera(liveVideo); } catch (e) { return toast(`Camera error: ${e.message}`, "error"); }
  liveOn = true;
  $("#live-toggle").textContent = "Stop camera";
  $("#live-placeholder").style.display = "none";
  overlay.width = liveVideo.videoWidth; overlay.height = liveVideo.videoHeight;
  liveLoop();
}
function stopLive() {
  liveOn = false;
  stopCamera(liveVideo);
  $("#live-toggle").textContent = "Start camera";
  $("#live-placeholder").style.display = "";
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

async function liveLoop() {
  // Sequential loop: send the next frame only when the previous answer is back,
  // so the server is never flooded and latency stays low.
  while (liveOn) {
    const t0 = performance.now();
    try {
      const fd = new FormData();
      fd.append("file", await grabFrame(liveVideo, 0.8), "frame.jpg");
      const r = await api(`/api/recognize?mark_attendance=${$("#live-mark").checked}`, { method: "POST", body: fd });
      if (!liveOn) break;
      drawBoxes(overlay.getContext("2d"), r.faces, overlay.width, true);
      $("#live-latency").textContent = `${r.latency_ms} ms`;
      $("#live-faces").textContent = r.faces.length;
      $("#live-fps").textContent = (1000 / (performance.now() - t0)).toFixed(1);
      r.faces.forEach(logEvent);
    } catch (e) { toast(`Recognition: ${e.message}`, "error"); await new Promise((res) => setTimeout(res, 1000)); }
    const wait = 150 - (performance.now() - t0);
    if (wait > 0) await new Promise((res) => setTimeout(res, wait));
  }
}

function drawBoxes(ctx, faces, width, mirror) {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  const scale = Math.max(2, width / 320);
  ctx.lineWidth = scale; ctx.font = `600 ${7 * scale}px Segoe UI, sans-serif`;
  for (const f of faces) {
    let [x, y, w, h] = f.bbox;
    if (mirror) x = width - x - w;
    const color = f.matched ? "#2ecc71" : "#ff5d5d";
    ctx.strokeStyle = color; ctx.strokeRect(x, y, w, h);
    const label = f.matched ? `${f.name}  ${(f.similarity * 100).toFixed(0)}%` : "Unknown";
    const tw = ctx.measureText(label).width + 6 * scale, th = 10 * scale;
    ctx.fillStyle = color; ctx.fillRect(x - scale / 2, y - th, tw, th);
    ctx.fillStyle = "#0b0d12"; ctx.fillText(label, x + 3 * scale, y - 2.8 * scale);
  }
}

function logEvent(f) {
  if (!f.attendance || f.attendance === "cooldown") return;
  const key = `${f.person_id}:${f.attendance}`;
  if (Date.now() - (lastEvent[key] || 0) < 5000) return;
  lastEvent[key] = Date.now();
  const li = document.createElement("li");
  const what = f.attendance === "checked_in" ? `<span class="ok">checked in</span>` : `<span class="warn">seen again</span>`;
  li.innerHTML = `<span><b>${esc(f.name)}</b> ${what}</span><span class="t">${new Date().toLocaleTimeString()}</span>`;
  $("#live-events").prepend(li);
  if (f.attendance === "checked_in") toast(`✔ ${f.name} checked in`, "success");
}

// ------------------------------------------------------------------ registration
const regCam = $("#reg-video");
let samples = []; // Blobs

$("#reg-cam").onclick = async () => {
  if (regCam.srcObject) { stopCamera(regCam); setRegCam(false); return; }
  try { await startCamera(regCam); setRegCam(true); } catch (e) { toast(`Camera error: ${e.message}`, "error"); }
};
function setRegCam(on) {
  $("#reg-cam").textContent = on ? "Stop camera" : "Start camera";
  $("#reg-capture").disabled = $("#reg-burst").disabled = !on;
  $("#reg-placeholder").style.display = on ? "none" : "";
}
$("#reg-capture").onclick = async () => addSample(await grabFrame(regCam, 0.92));
$("#reg-burst").onclick = async () => {
  $("#reg-burst").disabled = true;
  for (let i = 0; i < 5 && regCam.srcObject; i++) {
    addSample(await grabFrame(regCam, 0.92));
    await new Promise((r) => setTimeout(r, 600));
  }
  $("#reg-burst").disabled = !regCam.srcObject;
};
function addSample(blob) {
  samples.push(blob);
  renderThumbs();
}
function renderThumbs() {
  $("#reg-thumbs").innerHTML = "";
  samples.forEach((b, i) => {
    const d = document.createElement("div"); d.className = "thumb";
    const img = new Image(); img.src = URL.createObjectURL(b);
    const x = document.createElement("button"); x.className = "x"; x.type = "button"; x.textContent = "×";
    x.onclick = () => { samples.splice(i, 1); renderThumbs(); };
    d.append(img, x); $("#reg-thumbs").append(d);
  });
}

$("#reg-form").onsubmit = async (e) => {
  e.preventDefault();
  const form = e.target, fd = new FormData(form), files = $("#reg-files").files;
  fd.delete("files");
  samples.forEach((b, i) => fd.append("files", b, `webcam_${i + 1}.jpg`));
  for (const f of files) fd.append("files", f, f.name);
  if (!samples.length && !files.length) return toast("Capture or upload at least one photo", "error");
  const btn = form.querySelector("button[type=submit]"); btn.disabled = true;
  $("#reg-msg").textContent = "Processing…";
  try {
    const r = await api("/api/persons", { method: "POST", body: fd });
    $("#reg-msg").innerHTML = `<span class="ok">Registered ${esc(r.person.name)} with ${r.accepted} sample(s).</span>` +
      (r.rejected.length ? `\n<span class="warn">Skipped:\n• ${r.rejected.map(esc).join("\n• ")}</span>` : "");
    toast(`Registered ${r.person.name}`, "success");
    form.reset(); samples = []; renderThumbs();
  } catch (err) {
    $("#reg-msg").innerHTML = `<span class="bad">${esc(err.message)}</span>`;
  } finally { btn.disabled = false; }
};

// ------------------------------------------------------------------ people
let people = [];
async function loadPeople() {
  try { people = await api("/api/persons"); renderPeople(); } catch (e) { toast(e.message, "error"); }
}
$("#people-search").oninput = renderPeople;
function renderPeople() {
  const q = $("#people-search").value.toLowerCase();
  const list = people.filter((p) => `${p.name} ${p.employee_id} ${p.department}`.toLowerCase().includes(q));
  $("#people-grid").innerHTML = list.length ? list.map((p) => `
    <div class="person">
      <img src="/api/persons/${p.id}/avatar?t=${p.samples}" onerror="this.outerHTML='<span class=noimg>${esc(p.name[0] || "?")}</span>'">
      <div class="nm">${esc(p.name)}</div>
      <div class="meta">${esc(p.employee_id)}${p.department ? " · " + esc(p.department) : ""}<br>${p.samples} face sample(s)</div>
      <div class="acts">
        <button data-add="${p.id}">+ Photos</button>
        <button class="danger" data-del="${p.id}">Delete</button>
      </div>
    </div>`).join("") : `<p class="hint">No people registered yet. Use the Register tab.</p>`;
}
$("#people-grid").onclick = async (e) => {
  const del = e.target.dataset.del, add = e.target.dataset.add;
  if (del) {
    const p = people.find((x) => x.id == del);
    if (!confirm(`Delete ${p.name} and all their face data and attendance records?`)) return;
    try { await api(`/api/persons/${del}`, { method: "DELETE" }); toast(`Deleted ${p.name}`); loadPeople(); }
    catch (err) { toast(err.message, "error"); }
  }
  if (add) {
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = "image/*"; inp.multiple = true;
    inp.onchange = async () => {
      const fd = new FormData(); for (const f of inp.files) fd.append("files", f, f.name);
      try {
        const r = await api(`/api/persons/${add}/photos`, { method: "POST", body: fd });
        toast(`Added ${r.accepted} sample(s)` + (r.rejected.length ? `, skipped ${r.rejected.length}` : ""), r.accepted ? "success" : "error");
        loadPeople();
      } catch (err) { toast(err.message, "error"); }
    };
    inp.click();
  }
};

// ------------------------------------------------------------------ attendance
$("#att-date").value = today();
$("#att-date").onchange = loadAttendance;
async function loadAttendance() {
  const d = $("#att-date").value || today();
  $("#att-export").href = `/api/attendance/export?day=${d}`;
  try {
    const rows = await api(`/api/attendance?day=${d}`);
    $("#att-body").innerHTML = rows.length ? rows.map((r) => `<tr><td>${esc(r.name)}</td><td>${esc(r.employee_id)}</td>
      <td>${esc(r.department)}</td><td>${r.first_seen.slice(11)}</td><td>${r.last_seen.slice(11)}</td>
      <td>${(r.confidence * 100).toFixed(1)}%</td></tr>`).join("")
      : `<tr><td colspan="6" class="empty">No attendance recorded for ${d}</td></tr>`;
  } catch (e) { toast(e.message, "error"); }
}

// ------------------------------------------------------------------ photo search
$("#photo-file").onchange = async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image(); img.src = URL.createObjectURL(file); await img.decode();
  const canvas = $("#photo-canvas"); canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d");
  $("#photo-msg").textContent = "Analyzing…";
  try {
    const fd = new FormData(); fd.append("file", file, file.name);
    const r = await api(`/api/recognize?mark_attendance=${$("#photo-mark").checked}`, { method: "POST", body: fd });
    // Server may have decoded a slightly different size (e.g. EXIF); scale boxes accordingly
    const sx = img.naturalWidth / r.image_size[0];
    const faces = r.faces.map((f) => ({ ...f, bbox: f.bbox.map((v) => v * sx) }));
    drawBoxes(ctx, faces, canvas.width, false);
    ctx.globalCompositeOperation = "destination-over"; ctx.drawImage(img, 0, 0); ctx.globalCompositeOperation = "source-over";
    const known = faces.filter((f) => f.matched);
    $("#photo-msg").innerHTML = `${faces.length} face(s) found, ${known.length} recognized in ${r.latency_ms} ms` +
      (known.length ? `: <b>${known.map((f) => esc(f.name)).join(", ")}</b>` : "");
  } catch (err) { $("#photo-msg").innerHTML = `<span class="bad">${esc(err.message)}</span>`; }
};

loadDashboard();
