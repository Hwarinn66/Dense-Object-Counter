"use strict";
const byId = id => document.getElementById(id);
let requesting = false, latestStatus = null, renderedId = null, backendAvailable = false, actionEpoch = 0;
const resetButton = byId("resetButton"), autoButton = byId("autoButton");
const modeCards = [...document.querySelectorAll(".mode-card")];
let choosingMode = false, pendingMode = null, groupsKey = "";
const activeMode = () => latestStatus?.modes.find(mode => mode.key === latestStatus.mode) || null;
function renderMode() {
  const mode = activeMode(), choosing = choosingMode || !mode;
  byId("modeChooser").hidden = !choosing; byId("dashboard").hidden = choosing;
  byId("modeCancel").hidden = !mode; byId("modeCancel").disabled = requesting;
  byId("modeName").textContent = mode ? mode.label : "—";
  for (const card of modeCards) {
    const info = latestStatus?.modes.find(item => item.key === card.dataset.mode);
    const loading = (pendingMode || latestStatus?.mode_loading) === card.dataset.mode;
    card.disabled = requesting || !backendAvailable || Boolean(latestStatus?.mode_loading);
    card.setAttribute("aria-pressed", String(Boolean(mode) && mode.key === card.dataset.mode));
    card.querySelector("[data-mode-state]").textContent = loading ? "Memuat model..." : !info ? "" :
      !info.model_ready ? "Model belum terpasang" : mode?.key === info.key ? "Sedang dipakai" : "Siap dipakai";
  }
  if (mode && groupsKey !== mode.key) { groupsKey = mode.key; renderCounts(null); }
}
function renderCounts(groups) {
  const list = groups || activeMode()?.groups || [], box = byId("countGroups"), unit = document.querySelector(".count-display").dataset.unit;
  box.classList.toggle("multiple", list.length > 1);
  box.replaceChildren(...list.map(group => {
    const item = document.createElement("div"), label = document.createElement("span"), row = document.createElement("div");
    const value = document.createElement("strong"), suffix = document.createElement("span");
    label.className = "count-label"; label.textContent = group.label; label.style.setProperty("--group", group.color);
    value.textContent = group.count ?? "—"; value.dataset.count = group.key; suffix.className = "unit"; suffix.textContent = unit;
    row.append(value, suffix); item.append(label, row); return item;
  }));
}
function notice(id, message) { const el = byId(id); el.textContent = message || ""; el.hidden = !message; }
function buttons() {
  const busy = requesting || Boolean(latestStatus?.processing);
  resetButton.disabled = busy || !backendAvailable;
  const auto = latestStatus?.auto;
  autoButton.disabled = requesting || !backendAvailable || !auto;
  autoButton.textContent = auto ? (auto.enabled ? "AUTO: ON" : "AUTO: OFF") : "AUTO: —";
  autoButton.setAttribute("aria-pressed", String(Boolean(auto?.enabled)));
}
function autoText(auto) {
  if (!auto) return "";
  if (!auto.enabled) return "Hitung otomatis mati. Tekan AUTO untuk menyalakan.";
  if (auto.error) return auto.error;
  switch (auto.state) {
    case "moving": return "Ada gerakan, menunggu benda diam...";
    case "settling": return auto.armed ? `Diam ${auto.still_seconds.toFixed(1)} / ${auto.required_seconds} detik` : "Menunggu perubahan susunan...";
    case "counting": return "Menghitung otomatis...";
    case "camera_unavailable": return "Menunggu kamera...";
    default: return "Selesai. Tambah, ambil, atau geser benda untuk hitung ulang.";
  }
}
function clearResult() {
  renderedId = null; renderCounts(null); byId("countCaption").textContent = "Siapkan benda di area counting.";
  byId("resultState").textContent = "BELUM DIHITUNG";
  for (const id of ["processingTime", "snapshotResolution", "tileInfo"]) byId(id).textContent = "—";
  byId("resultEmpty").hidden = false;
  for (const id of ["resultContainer", "fullImageLink", "timingDetails"]) byId(id).hidden = true;
  byId("resultImage").removeAttribute("src"); byId("fullImageLink").removeAttribute("href"); notice("resultWarning", "");
}
function showResult(result) {
  if (!result || result.result_id === renderedId) return;
  renderedId = result.result_id; renderCounts(result.groups);
  byId("countCaption").textContent = `${result.groups.map(group => `${group.label} = ${group.count}`).join("  ·  ")}. Verifikasi hasil di bawah.`;
  byId("resultState").textContent = "SNAPSHOT SELESAI";
  byId("processingTime").textContent = `${result.processing_time.toFixed(2)} sec`;
  byId("snapshotResolution").textContent = `${result.image_resolution.width} × ${result.image_resolution.height}`;
  byId("tileInfo").textContent = `${result.tile_count} / ${result.snapshot_source === "still_endpoint" ? "Still image" : "Video frame"}`;
  byId("resultImage").src = result.image_url; byId("fullImageLink").href = result.image_url; byId("resultEmpty").hidden = true;
  for (const id of ["resultContainer", "fullImageLink", "timingDetails"]) byId(id).hidden = false;
  byId("timingText").textContent = Object.entries(result.timings).map(([key, value]) => `${key}: ${value.toFixed(3)} sec`).join("\n") +
    `\nROI (xyxy): ${result.roi.join(", ")}\nRaw detections: ${result.raw_detection_count}\nFinal detections: ${result.count}`;
  notice("resultWarning", result.warnings.join("\n"));
}
async function api(url, method = "GET") {
  const controller = new AbortController(); const timer = method === "GET" ? setTimeout(() => controller.abort(), 5000) : null;
  let response; try { response = await fetch(url, {method, cache: "no-store", signal: controller.signal}); } finally { if (timer) clearTimeout(timer); }
  let data; try { data = await response.json(); } catch { throw new Error(`Respons server tidak valid (HTTP ${response.status})`); }
  if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`); return data;
}
async function pollStatus() {
  const epoch = actionEpoch;
  try {
    const status = await api("/api/status"); if (epoch !== actionEpoch) return;
    latestStatus = status; backendAvailable = true; renderMode();
    byId("cameraStatus").textContent = status.camera_state.toUpperCase();
    byId("statusDot").className = `dot ${status.camera_state}`;
    const r = status.camera_resolution; byId("liveResolution").textContent = r ? `${r.width} × ${r.height}` : "— × —";
    byId("detectorName").textContent = status.detector;
    const messages = [];
    if (!status.camera_connected) messages.push("Menunggu kamera. Periksa IP Webcam dan koneksi jaringan; reconnect berjalan otomatis.");
    if (!status.detector_loaded) messages.push(status.detector_error || "Detector belum tersedia.");
    if (!status.roi_calibrated) messages.push("Kalibrasikan ROI ke tanda fisik 90 × 90 cm sebelum memakai hasil untuk operasional.");
    if (status.detector.toLowerCase().includes("opencv")) messages.push("Mode baseline OpenCV: benda yang bersentuhan dapat menjadi satu blob.");
    notice("systemNotice", messages.join("\n"));
    byId("autoStatus").textContent = autoText(status.auto);
    if (!requesting) { if (status.last_result) showResult(status.last_result); else if (!status.processing) clearResult(); }
  } catch (error) {
    if (epoch !== actionEpoch) return; backendAvailable = false; byId("cameraStatus").textContent = "DISCONNECTED";
    byId("statusDot").className = "dot disconnected"; notice("systemNotice", "Backend tidak dapat dihubungi. Periksa proses Python; dashboard akan mencoba kembali.");
  }
  buttons(); renderMode();
}
for (const card of modeCards) card.addEventListener("click", async () => {
  actionEpoch++; requesting = true; pendingMode = card.dataset.mode; notice("modeError", ""); buttons(); renderMode();
  try { await api(`/api/mode/${pendingMode}`, "POST"); clearResult(); choosingMode = false; notice("connectionError", ""); }
  catch (error) { notice("modeError", error.message); }
  finally { actionEpoch++; requesting = false; pendingMode = null; await pollStatus(); }
});
byId("modeChange").addEventListener("click", () => { choosingMode = true; notice("modeError", ""); renderMode(); modeCards[0].focus(); });
byId("modeCancel").addEventListener("click", () => { choosingMode = false; renderMode(); byId("modeChange").focus(); });
resetButton.addEventListener("click", async () => { if (resetButton.disabled) return; actionEpoch++; requesting = true; buttons();
  try { await api("/api/reset", "POST"); clearResult(); notice("connectionError", ""); } catch (error) { notice("connectionError", error.message); }
  finally { actionEpoch++; requesting = false; await pollStatus(); }
});
autoButton.addEventListener("click", async () => { if (autoButton.disabled) return; actionEpoch++; requesting = true; buttons();
  try { await api(`/api/auto/${latestStatus?.auto?.enabled ? "off" : "on"}`, "POST"); notice("connectionError", ""); } catch (error) { notice("connectionError", error.message); }
  finally { actionEpoch++; requesting = false; await pollStatus(); }
});
byId("liveCamera").addEventListener("error", () => { setTimeout(() => { byId("liveCamera").src = `/video_feed?t=${Date.now()}`; }, 2000); });
byId("resultImage").addEventListener("error", () => notice("connectionError", "Gambar hasil gagal dimuat. Coba buka resolusi penuh atau tekan RESET untuk hitung ulang."));
(async function pollingLoop() { await pollStatus(); setTimeout(pollingLoop, Number(document.body.dataset.pollMs) || 2000); })();
