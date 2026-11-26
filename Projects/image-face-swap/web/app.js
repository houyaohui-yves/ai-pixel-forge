"use strict";

const $ = (id) => document.getElementById(id);
const state = { status: null, analysis: null, selectedFace: null, targetFilename: "", modelId: "", swapMode: "identity", sourceIdentityId: "", profileItems: new Set(), profileBusy: false, identityLoading: false, busy: false, libraryBusy: false, importBusy: false, identityId: null, identity: null, statusRequest: 0, identityRequest: 0 };
const training = { jobs: [], active_id: null, selectedId: null, loaded: false, connected: false, busy: false, polling: false, version: 0, selectorSignature: "" };
const trainingStateNames = { preparing: "准备训练", running: "训练中", stopping: "正在保存", paused: "已暂停", completed: "本轮完成", failed: "训练失败" };

function isTrainingActive() { return training.loaded ? Boolean(training.active_id) : Boolean(state.status?.training_active); }
function selectedTrainingJob() { return training.jobs.find((job) => job.id === training.selectedId); }
function selectedSourceIdentity() { return state.status?.identities?.find((identity) => identity.id === state.sourceIdentityId); }
function isVideoBusy() { return window.faceworkVideo ? window.faceworkVideo.isBusy() : Boolean(state.status?.video_active); }
function isDiagnosticsBusy() { return window.faceworkDiagnostics ? window.faceworkDiagnostics.isBusy() : Boolean(state.status?.comparison_active); }
function isOperationBusy() { return state.busy || state.libraryBusy || state.importBusy || isVideoBusy() || isDiagnosticsBusy(); }
function identityEngineReady() { return state.status?.identity_engine?.ready === true; }
function sourceReady() { return state.swapMode === "identity" ? identityEngineReady() && selectedSourceIdentity()?.profile?.ready === true : Boolean(state.modelId); }

async function api(path, options = {}) {
  const response = await fetch(path, { ...options, headers: { ...(options.body ? { "Content-Type": "application/json" } : {}), ...options.headers }, cache: "no-store" });
  const text = await response.text();
  let data;
  try { data = text ? JSON.parse(text) : {}; } catch { data = null; }
  if (!response.ok) {
    const detail = data?.error ?? data?.detail ?? data?.message;
    throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `本地服务返回错误（${response.status}）`);
  }
  if (data === null) throw new Error("本地服务返回了无法识别的数据，请检查服务日志。");
  return data;
}

function showError(error) {
  $("global-error-text").textContent = error instanceof Error ? error.message : String(error);
  $("global-error").hidden = false;
}

function clearError() { $("global-error").hidden = true; }
function deviceText(value) {
  if (typeof value === "string") return value;
  if (!value) return "设备信息未提供";
  return value.name || value.label || value.type || JSON.stringify(value);
}
function setPage(page) {
  const titles = { workspace: "图片换脸", video: "视频换脸", library: "人物素材库", training: "模型训练", diagnostics: "人物试换对比" };
  if (!Object.hasOwn(titles, page)) page = "workspace";
  for (const name of Object.keys(titles)) $(`${name}-page`).hidden = name !== page;
  document.querySelectorAll("[data-page]").forEach((button) => { button.classList.toggle("active", button.dataset.page === page); button.setAttribute("aria-current", button.dataset.page === page ? "page" : "false"); });
  $("breadcrumb").replaceChildren(document.createTextNode(`工作空间 / ${titles[page]}`));
  if (location.hash !== `#${page}`) history.replaceState(null, "", `#${page}`);
}

async function refreshStatus() {
  const request = ++state.statusRequest;
  $("refresh-status").disabled = true;
  $("refresh-models").disabled = true;
  try {
    const status = await api("/api/status");
    if (request !== state.statusRequest) return;
    state.status = status;
    const issues = Array.isArray(status.issues) ? status.issues : [];
    $("runtime-issues").textContent = issues.join("；");
    $("runtime-issues").hidden = !issues.length;
    $("connection-light").className = "status-light connected";
    $("runtime-state").textContent = "本地服务已连接";
    $("runtime-device").textContent = deviceText(status.device);
    $("runtime-device").title = deviceText(status.device);
    const models = Array.isArray(status.models) ? status.models : [];
    if (!models.some((model) => model.id === state.modelId)) state.modelId = models[0]?.id ?? "";
    $("model-select").replaceChildren();
    if (!models.length) $("model-select").add(new Option("暂无可用人物模型", ""));
    for (const model of models) $("model-select").add(new Option(model.name || model.id, model.id));
    $("model-select").value = state.modelId;
    $("model-select").disabled = !models.length || state.busy;
    $("no-models").hidden = models.length > 0;
    renderModelDescription();
    renderIdentities();
    renderSourceIdentities();
    const currentIdentity = status.identities?.find((identity) => identity.id === state.identity?.id);
    if (currentIdentity) state.identity.profile = currentIdentity.profile;
    renderProfileControls();
    renderTrainingPeople();
    $("training-device").textContent = `${deviceText(status.device).toUpperCase()} · 本地训练`;
    updateGPUControls();
  } catch (error) {
    if (request !== state.statusRequest) return;
    $("connection-light").className = "status-light failed";
    $("runtime-state").textContent = "本地服务连接失败";
    $("runtime-device").textContent = "检查服务是否运行";
    showError(error);
  } finally {
    if (request === state.statusRequest) { $("refresh-status").disabled = false; $("refresh-models").disabled = false; }
  }
}

function renderModelDescription() {
  const model = state.status?.models?.find((entry) => entry.id === state.modelId);
  $("model-description").textContent = model ? [model.face_type ? `脸型 ${model.face_type}` : "", model.resolution ? `${model.resolution} × ${model.resolution}` : "", "已训练人物模型"].filter(Boolean).join(" · ") : "人物身份来自已训练模型。";
}

function renderSourceIdentities() {
  const identities = state.status?.identities ?? [];
  if (!identities.some((identity) => identity.id === state.sourceIdentityId)) {
    state.sourceIdentityId = identities.find((identity) => identity.profile?.ready)?.id || identities.find((identity) => identity.count > 0)?.id || identities[0]?.id || "";
  }
  const select = $("source-identity-select");
  select.replaceChildren();
  if (!identities.length) select.add(new Option("先创建人物并添加照片", ""));
  for (const identity of identities) {
    const label = identity.profile?.ready ? `档案已就绪 · ${identity.profile.count} 张` : identity.profile?.state === "stale" ? "档案需更新" : "尚未建档";
    select.add(new Option(`${identity.name} · ${label}`, identity.id));
  }
  select.value = state.sourceIdentityId;
  renderSwapMode();
}

function renderSwapMode() {
  const identityMode = state.swapMode === "identity";
  $("swap-mode").value = state.swapMode;
  $("identity-swap-settings").hidden = !identityMode;
  $("model-swap-settings").hidden = identityMode;
  const source = selectedSourceIdentity();
  let description = "先在人物素材库创建一个人物、添加照片并建立身份档案。";
  if (source?.profile?.ready) description = `${source.name} 的身份档案已就绪，使用 ${source.profile.count} 张素材，可直接用于不同目标照片。`;
  else if (source?.profile?.state === "stale") description = `${source.name} 的档案素材已改变，请到人物素材库更新档案后再使用。`;
  else if (source) description = `${source.name} 尚未建立身份档案，请先到人物素材库完成建档。`;
  $("source-identity-description").textContent = description;
  const engine = state.status?.identity_engine;
  const issues = Array.isArray(engine?.issues) ? engine.issues : [];
  $("identity-engine-issues").textContent = issues.join("；") || "人物身份换脸尚未就绪，请检查本地服务是否已更新。";
  $("identity-engine-issues").hidden = !state.status || engine?.ready === true;
  $("prepare-source-identity").textContent = source?.profile?.ready ? "管理这个人物的素材" : source ? "前往建立 / 更新身份档案" : "前往人物素材库";
  updateGPUControls();
}

async function openSourceLibrary() {
  if (isOperationBusy() || training.busy) return;
  setPage("library");
  if (state.sourceIdentityId) await loadIdentity(state.sourceIdentityId);
}

function updateSwapButton() {
  const ready = !isOperationBusy() && !isTrainingActive() && !training.busy && Boolean(state.analysis?.image_id) && state.selectedFace !== null && sourceReady() && state.status?.assets_ready !== false;
  $("swap-button").disabled = !ready;
  let help = "准备就绪，可以开始处理。";
  if (isVideoBusy()) help = "视频任务正在使用设备，请先在视频页暂停并等待保存完成。";
  else if (isOperationBusy()) help = state.profileBusy ? "正在建立身份档案，完成后即可换脸。" : "正在处理，请稍候。";
  else if (isTrainingActive() || training.busy) help = "请先在模型训练页暂停并保存，再进行图片换脸。";
  else if (state.status?.assets_ready === false) help = "检测或推理资源尚未就绪，请检查本地服务。";
  else if (state.swapMode === "identity" && !identityEngineReady()) help = "人物身份换脸尚未就绪，请查看上方提示。";
  else if (state.swapMode === "identity" && !selectedSourceIdentity()?.profile?.ready) help = "请先为选中的源人物建立或更新身份档案。";
  else if (state.swapMode === "model" && !state.modelId) help = "请先导入一个已训练的人物模型。";
  else if (!state.analysis) help = "请导入一张目标图片。";
  else if (state.selectedFace === null) help = "当前图片没有可选择的人脸，请更换图片。";
  $("process-help").textContent = help;
}

function setBusy(busy, message = "正在处理…") {
  state.busy = busy;
  document.body.classList.toggle("busy", busy);
  $("work-progress").hidden = !busy;
  $("work-progress-text").textContent = message;
  $("reset-workspace").disabled = busy;
  $("target-file").disabled = busy || isTrainingActive() || training.busy;
  $("model-select").disabled = busy || !state.status?.models?.length;
  for (const id of ["feather", "erode", "color-match"]) $(id).disabled = busy;
  document.querySelectorAll(".face-card").forEach((button) => { button.disabled = busy; });
  $("swap-button").querySelector("span").textContent = busy ? "正在处理…" : "开始图片换脸";
  updateGPUControls();
}

function clearResult() {
  $("result-image").hidden = true;
  $("result-image").removeAttribute("src");
  $("result-empty").hidden = false;
  $("result-meta").textContent = "等待处理";
  $("download-result").removeAttribute("href");
  $("download-result").classList.add("disabled");
  $("download-result").setAttribute("aria-disabled", "true");
  $("result-warnings").hidden = true;
}

function resetWorkspace() {
  if (state.busy) return;
  state.analysis = null;
  state.selectedFace = null;
  state.targetFilename = "";
  $("target-file").value = "";
  $("target-image").hidden = true;
  $("target-image").removeAttribute("src");
  $("target-empty").hidden = false;
  $("replace-image").hidden = true;
  $("image-dimensions").textContent = "未导入";
  $("image-filename").textContent = "图片会在本地服务中处理";
  $("face-count").textContent = "尚未检测";
  $("face-list").replaceChildren();
  $("faces-empty").hidden = false;
  $("faces-empty").textContent = "导入图片后，选择需要替换的人脸。";
  $("face-quality").hidden = true;
  clearResult();
  clearError();
  updateSwapButton();
}

function imageBase64(file) {
  if (file?.size > 30 * 1024 * 1024) return Promise.reject(new Error("单张图片不能超过 30 MiB。"));
  if (!file || !(/^image\/(jpeg|png|webp)$/i.test(file.type) || /\.(jpe?g|png|webp)$/i.test(file.name))) return Promise.reject(new Error("请选择 JPG、PNG 或 WEBP 图片。"));
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1]);
    reader.onerror = () => reject(new Error(`无法读取图片：${file.name}`));
    reader.readAsDataURL(file);
  });
}

async function analyzeImage(file) {
  if (!file || isOperationBusy()) return;
  if (isTrainingActive() || training.busy) { showError("请先在模型训练页暂停并保存，再导入目标图片。"); return; }
  resetWorkspace();
  clearError();
  setBusy(true, "正在读取图片、检测人脸并分析质量…");
  try {
    const image = await imageBase64(file);
    $("target-image").src = `data:${file.type || "image/jpeg"};base64,${image}`;
    $("target-image").hidden = false;
    $("target-empty").hidden = true;
    $("image-filename").textContent = file.name;
    const analysis = await api("/api/analyze", { method: "POST", body: JSON.stringify({ image }) });
    if (!analysis.image_id) throw new Error("人脸分析结果缺少图片标识，请检查本地服务。");
    state.analysis = analysis;
    state.targetFilename = file.name;
    const faces = Array.isArray(analysis.faces) ? analysis.faces : [];
    state.selectedFace = faces.length ? faces[0].index : null;
    if (analysis.url) $("target-image").src = analysis.url;
    $("replace-image").hidden = false;
    $("image-dimensions").textContent = `${analysis.width} × ${analysis.height}`;
    renderFaces();
  } catch (error) { showError(error); } finally { setBusy(false); }
}

function qualityChips(quality = {}) {
  const fragment = document.createDocumentFragment();
  for (const [key, label] of [["sharpness", "清晰度"], ["brightness", "亮度"], ["yaw", "朝向"]]) {
    if (quality[key] === undefined || quality[key] === null) continue;
    const chip = document.createElement("span");
    chip.className = "quality-chip";
    const number = Number(quality[key]);
    chip.textContent = `${label} ${Number.isFinite(number) ? number.toFixed(key === "yaw" ? 2 : 1) : String(quality[key])}`;
    fragment.append(chip);
  }
  for (const warning of Array.isArray(quality.warnings) ? quality.warnings : []) {
    const chip = document.createElement("span");
    chip.className = "quality-chip warning";
    chip.textContent = String(warning);
    fragment.append(chip);
  }
  return fragment;
}

function renderFaces() {
  const faces = state.analysis?.faces ?? [];
  $("face-count").textContent = `检测到 ${faces.length} 张人脸`;
  $("faces-empty").hidden = faces.length > 0;
  $("faces-empty").textContent = "没有检测到可用人脸。请尝试面部更清晰、角度更正的图片。";
  $("face-list").replaceChildren();
  faces.forEach((face, position) => {
    const button = document.createElement("button");
    button.className = `face-card${face.index === state.selectedFace ? " selected" : ""}`;
    button.type = "button";
    button.setAttribute("aria-pressed", face.index === state.selectedFace ? "true" : "false");
    if (face.crop_url) { const img = document.createElement("img"); img.src = face.crop_url; img.alt = `目标人脸 ${position + 1}`; button.append(img); }
    const caption = document.createElement("span");
    const title = document.createElement("strong"); title.textContent = `人脸 ${position + 1}`;
    const sub = document.createElement("small"); sub.textContent = face.index === state.selectedFace ? "当前选择" : "点击选择";
    caption.append(title, sub); button.append(caption);
    button.addEventListener("click", () => { if (state.busy || state.selectedFace === face.index) return; state.selectedFace = face.index; clearResult(); renderFaces(); updateSwapButton(); });
    button.disabled = state.busy;
    $("face-list").append(button);
  });
  const selected = faces.find((face) => face.index === state.selectedFace);
  $("face-quality").replaceChildren(qualityChips(selected?.quality));
  $("face-quality").hidden = !selected || !$("face-quality").childNodes.length;
}

async function swapImage() {
  if (isOperationBusy() || isTrainingActive() || training.busy || !state.analysis || state.selectedFace === null || !sourceReady()) return;
  clearError(); clearResult();
  setBusy(true, "正在载入人物模型、生成换脸结果并融合边缘…首次加载可能需要较长时间。");
  try {
    const source = state.swapMode === "identity" ? { engine: "identity", source_identity_id: state.sourceIdentityId } : { engine: "saehd", model_id: state.modelId };
    const result = await api("/api/swap", { method: "POST", body: JSON.stringify({ ...source, image_id: state.analysis.image_id, face_index: state.selectedFace, feather: Number($("feather").value), erode: Number($("erode").value), color_match: $("color-match").checked }) });
    if (!result.result_url) throw new Error("处理返回成功，但没有生成结果图片地址。");
    $("result-image").src = result.result_url;
    $("result-image").hidden = false; $("result-empty").hidden = true;
    const elapsed = Number(result.elapsed_ms);
    $("result-meta").textContent = `${Number.isFinite(elapsed) ? (elapsed / 1000).toFixed(1) + " 秒 · " : ""}${deviceText(result.device ?? state.status?.device)}`;
    $("download-result").href = result.result_url;
    $("download-result").download = `${state.targetFilename.replace(/\.[^.]+$/, "") || "facework"}-swap.png`;
    $("download-result").classList.remove("disabled"); $("download-result").setAttribute("aria-disabled", "false");
    if (Array.isArray(result.warnings) && result.warnings.length) {
      const list = document.createElement("ul");
      result.warnings.forEach((warning) => { const li = document.createElement("li"); li.textContent = String(warning); list.append(li); });
      $("result-warnings").replaceChildren(list); $("result-warnings").hidden = false;
    }
  } catch (error) { showError(error); } finally { setBusy(false); }
}

function renderIdentities() {
  const identities = state.status?.identities ?? [];
  $("identity-count").textContent = String(identities.length);
  $("people-empty").hidden = identities.length > 0;
  $("identity-list").replaceChildren();
  identities.forEach((identity) => {
    const button = document.createElement("button");
    button.className = `identity-button${identity.id === state.identityId ? " selected" : ""}`;
    button.type = "button"; button.disabled = isOperationBusy();
    const avatar = document.createElement("span"); avatar.className = "identity-avatar"; avatar.textContent = Array.from(identity.name || "人")[0];
    const caption = document.createElement("span");
    const name = document.createElement("strong"); name.textContent = identity.name;
    const count = document.createElement("small"); count.textContent = `${identity.count ?? 0} 张素材${identity.profile?.ready ? " · 已建档" : identity.profile?.state === "stale" ? " · 待更新" : ""}`;
    caption.append(name, count); button.append(avatar, caption);
    button.addEventListener("click", () => { if (!isOperationBusy()) loadIdentity(identity.id); });
    $("identity-list").append(button);
  });
  if (!state.identityId && identities.length) loadIdentity(identities[0].id);
}

async function loadIdentity(id) {
  const request = ++state.identityRequest;
  if (state.identityId !== id) state.profileItems.clear();
  state.identityId = id;
  state.identity = null;
  state.identityLoading = true;
  $("selected-identity-name").textContent = "正在读取素材…";
  $("library-items").replaceChildren();
  $("library-empty").hidden = true;
  $("add-library-images").disabled = true;
  $("export-identity").classList.add("disabled");
  $("export-identity").setAttribute("aria-disabled", "true");
  renderProfileControls();
  renderIdentities();
  try {
    const identity = await api(`/api/identities/${encodeURIComponent(id)}`);
    if (request !== state.identityRequest) return;
    state.identity = identity;
    state.profileItems = new Set([...state.profileItems].filter((itemId) => identity.items?.some((item) => item.id === itemId)));
    state.identityLoading = false;
    renderLibraryItems();
  } catch (error) {
    if (request !== state.identityRequest) return;
    state.identity = null;
    $("selected-identity-name").textContent = "素材读取失败";
    $("library-summary").textContent = "点击左侧人物可重新读取。";
    showError(error);
  } finally {
    if (request === state.identityRequest) { state.identityLoading = false; updateGPUControls(); }
  }
}

function renderLibraryItems() {
  const identity = state.identity;
  if (!identity) return;
  const items = Array.isArray(identity.items) ? identity.items : [];
  $("selected-identity-name").textContent = identity.name;
  const warningsCount = items.filter((item) => item.quality?.warnings?.length).length;
  $("library-summary").textContent = `${items.length} 张素材${warningsCount ? ` · ${warningsCount} 张有质量提示` : ""}`;
  if (identity.coverage) $("library-summary").textContent += ` · 朝向分布：左 ${identity.coverage.left} / 正 ${identity.coverage.front} / 右 ${identity.coverage.right}（估算）`;
  $("library-empty").hidden = items.length > 0;
  $("library-items").replaceChildren();
  $("add-library-images").disabled = state.libraryBusy || isTrainingActive() || training.busy;
  $("export-identity").href = `/api/identities/${encodeURIComponent(identity.id)}/export`;
  $("export-identity").download = `${identity.name}-faces.zip`;
  $("export-identity").classList.toggle("disabled", !items.length || state.libraryBusy);
  $("export-identity").setAttribute("aria-disabled", String(!items.length || state.libraryBusy));
  for (const item of items) {
    const card = document.createElement("article"); card.className = `library-item${state.profileItems.has(item.id) ? " profile-selected" : ""}`;
    const imageWrap = document.createElement("div"); imageWrap.className = "library-item-image";
    const image = document.createElement("img"); image.src = item.url; image.alt = item.filename || "人物素材"; image.loading = "lazy";
    const remove = document.createElement("button"); remove.className = "delete-item"; remove.type = "button"; remove.textContent = "×"; remove.title = "删除这张素材"; remove.setAttribute("aria-label", `删除素材 ${item.filename || item.id}`); remove.disabled = state.libraryBusy;
    remove.addEventListener("click", () => deleteItem(identity.id, item));
    imageWrap.append(image, remove);
    const info = document.createElement("div"); info.className = "library-item-info";
    const name = document.createElement("div"); name.className = "library-item-name"; name.textContent = item.filename || item.id; name.title = name.textContent;
    const quality = document.createElement("div"); quality.className = "quality-report"; quality.append(qualityChips(item.quality));
    const selection = document.createElement("label"); selection.className = "profile-item-choice";
    const checkbox = document.createElement("input"); checkbox.type = "checkbox"; checkbox.className = "profile-item-checkbox"; checkbox.value = item.id; checkbox.checked = state.profileItems.has(item.id);
    const choiceText = document.createElement("span"); choiceText.textContent = "用于建立档案";
    checkbox.addEventListener("change", () => {
      if (checkbox.checked && state.profileItems.size >= 12) { checkbox.checked = false; showError("每份身份档案最多选择 12 张照片。请保留清晰、有代表性的素材。"); return; }
      if (checkbox.checked) state.profileItems.add(item.id); else state.profileItems.delete(item.id);
      card.classList.toggle("profile-selected", checkbox.checked);
      renderProfileControls();
    });
    selection.append(checkbox, choiceText);
    if (identity.profile?.item_ids?.includes(item.id)) {
      const badge = document.createElement("small"); badge.className = "profile-item-used";
      badge.textContent = identity.profile.ready ? "当前档案使用中" : "旧档案素材";
      info.append(badge);
    }
    info.append(name, selection, quality); card.append(imageWrap, info); $("library-items").append(card);
  }
  updateGPUControls();
}

function renderProfileControls() {
  const identity = state.identity;
  $("identity-profile-panel").hidden = !identity;
  const locked = isOperationBusy() || isTrainingActive() || training.busy || state.identityLoading;
  const profile = identity?.profile;
  const ready = profile?.ready === true;
  const stale = profile?.state === "stale";
  const count = state.profileItems.size;
  $("identity-profile-badge").textContent = state.profileBusy ? "正在建档" : ready ? "可用于换脸" : stale ? "需要更新" : "尚未建立";
  $("identity-profile-status").textContent = ready ? `已使用 ${profile.count} 张照片建立档案，可用于不同目标。` : stale ? "档案使用的素材已改变，请重新建立后使用。" : "添加照片后，在这里建立人物身份档案。";
  $("build-identity-profile").textContent = state.profileBusy ? "正在建立…" : ready || stale ? "更新身份档案" : "建立身份档案";
  $("build-identity-profile").disabled = locked || !identity?.items?.length || !identityEngineReady();
  $("use-identity-profile").disabled = locked || !ready || !identityEngineReady();
  $("clear-profile-selection").disabled = locked || !count;
  $("identity-profile-selection").textContent = count ? `已勾选 ${count} / 12 张，将使用这些照片更新档案。` : "未勾选照片时，自动挑选最多 8 张；也可勾选 1～12 张。";
  let help = "建立档案只提取并保存人物特征，不会启动训练。首次载入可能稍慢。";
  if (state.profileBusy) help = "正在本机提取人物特征，请保持服务运行；完成后会保存档案。";
  else if (isTrainingActive() || training.busy) help = "请先暂停并保存训练，再建立或使用身份档案。";
  else if (!identityEngineReady()) help = state.status?.identity_engine?.issues?.join("；") || "人物身份换脸尚未就绪，请检查本地服务是否已更新。";
  else if (!identity?.items?.length) help = "先添加至少一张清晰的人物照片。";
  $("identity-profile-help").textContent = help;
  document.querySelectorAll(".profile-item-checkbox").forEach((checkbox) => { checkbox.disabled = locked || (count >= 12 && !checkbox.checked); });
}

async function buildIdentityProfile() {
  if ($("build-identity-profile").disabled || !state.identity) return;
  const identityId = state.identity.id;
  const payload = state.profileItems.size ? { item_ids: [...state.profileItems] } : {};
  state.profileBusy = true;
  clearError();
  setLibraryBusy(true, "正在提取人物特征并保存身份档案…首次载入可能需要较长时间。");
  try {
    const response = await api(`/api/identities/${encodeURIComponent(identityId)}/profile`, { method: "POST", body: JSON.stringify(payload) });
    if (!response.profile?.ready) throw new Error("身份档案没有成功就绪，请检查素材后重试。");
    if (state.identityId === identityId) {
      if (response.identity?.id === identityId) state.identity = response.identity;
      else if (state.identity) state.identity.profile = response.profile;
      state.profileItems.clear();
      renderLibraryItems();
    }
    state.sourceIdentityId = identityId;
    clearResult();
    await refreshStatus();
  } catch (error) { showError(error); }
  finally { state.profileBusy = false; setLibraryBusy(false); }
}

function useIdentityProfile() {
  if ($("use-identity-profile").disabled || !state.identity) return;
  state.sourceIdentityId = state.identity.id;
  state.swapMode = "identity";
  renderSourceIdentities();
  clearResult();
  setPage("workspace");
}

function setLibraryBusy(busy, message = "正在处理素材…") {
  state.libraryBusy = busy;
  $("library-progress").hidden = !busy;
  $("library-progress-text").textContent = message;
  $("create-identity-button").disabled = busy;
  $("identity-name").disabled = busy;
  $("library-files").disabled = busy || isTrainingActive() || training.busy;
  $("add-library-images").disabled = busy || !state.identity || isTrainingActive() || training.busy;
  document.querySelectorAll(".identity-button, .delete-item").forEach((button) => { button.disabled = busy; });
  if (state.identity) { $("export-identity").classList.toggle("disabled", busy || !state.identity.items?.length); $("export-identity").setAttribute("aria-disabled", String(busy || !state.identity.items?.length)); }
  updateGPUControls();
}

async function createIdentity(event) {
  event.preventDefault();
  const name = $("identity-name").value.trim();
  if (!name || isOperationBusy()) return;
  clearError(); setLibraryBusy(true, "正在创建人物素材库…");
  try {
    const identity = await api("/api/identities", { method: "POST", body: JSON.stringify({ name }) });
    if (!identity.id) throw new Error("创建人物后没有收到有效标识。");
    $("identity-name").value = "";
    state.identityId = identity.id;
    await refreshStatus();
    await loadIdentity(identity.id);
  } catch (error) { showError(error); } finally { setLibraryBusy(false); }
}

async function uploadLibraryFiles(files) {
  if (!files.length || !state.identityId || isOperationBusy() || state.identityLoading) return;
  if (isTrainingActive() || training.busy) { showError("请先暂停并保存训练，再添加新照片。"); return; }
  const identityId = state.identityId;
  const errors = [];
  clearError(); setLibraryBusy(true);
  try {
    for (let index = 0; index < files.length; index += 1) {
      const file = files[index];
      $("library-progress-text").textContent = `正在整理 ${index + 1} / ${files.length}：${file.name}`;
      try {
        const image = await imageBase64(file);
        await api(`/api/identities/${encodeURIComponent(identityId)}/items`, { method: "POST", body: JSON.stringify({ image, filename: file.name }) });
      } catch (error) { errors.push(`${file.name}：${error.message}`); }
    }
    await loadIdentity(identityId);
    await refreshStatus();
    if (errors.length) showError(`以下 ${errors.length} 张图片未能加入素材库：${errors.join("；")}`);
  } finally { $("library-files").value = ""; setLibraryBusy(false); }
}

async function deleteItem(identityId, item) {
  if (isOperationBusy() || isTrainingActive() || training.busy || !window.confirm(`确定删除这张素材吗？\n${item.filename || item.id}\n原始上传照片不会被修改。`)) return;
  clearError(); setLibraryBusy(true, "正在删除素材…");
  try {
    await api(`/api/identities/${encodeURIComponent(identityId)}/items/${encodeURIComponent(item.id)}`, { method: "DELETE" });
    await loadIdentity(identityId);
    await refreshStatus();
  } catch (error) { showError(error); } finally { setLibraryBusy(false); }
}

async function importModel(event) {
  event.preventDefault();
  if (isTrainingActive() || training.busy || isOperationBusy()) return;
  state.importBusy = true;
  const button = $("import-model-button");
  button.disabled = true;
  button.textContent = "检查模型…";
  updateGPUControls();
  clearError();
  try {
    await api("/api/models", { method: "POST", body: JSON.stringify({ directory: $("model-directory").value.trim(), name: $("model-name").value.trim() }) });
    await refreshStatus();
    $("import-feedback").textContent = "模型已加入列表。请选择模型并生成预览，检查实际效果。";
  } catch (error) { $("import-feedback").textContent = ""; showError(error); }
  finally { state.importBusy = false; button.textContent = "导入模型"; updateGPUControls(); }
}

function updateGPUControls() {
  const trainingLocked = isTrainingActive() || training.busy;
  const locked = isOperationBusy() || trainingLocked;
  document.body.classList.toggle("training-active", trainingLocked);
  document.body.classList.toggle("operation-active", locked);
  $("target-file").disabled = locked;
  $("target-dropzone").setAttribute("aria-disabled", String(locked));
  $("reset-workspace").disabled = locked;
  $("swap-mode").disabled = locked;
  $("source-identity-select").disabled = locked || !state.status?.identities?.length;
  $("prepare-source-identity").disabled = locked;
  $("model-select").disabled = locked || !state.status?.models?.length;
  $("import-model-button").disabled = locked;
  $("library-files").disabled = locked || state.identityLoading;
  $("add-library-images").disabled = locked || !state.identity || state.identityLoading;
  $("create-identity-button").disabled = locked;
  $("identity-name").disabled = locked;
  for (const id of ["feather", "erode", "color-match"]) $(id).disabled = locked;
  document.querySelectorAll(".identity-button").forEach((button) => { button.disabled = isOperationBusy(); });
  document.querySelectorAll(".delete-item, .face-card").forEach((button) => { button.disabled = locked; });
  renderProfileControls();
  updateSwapButton();
  renderTrainingControls();
  window.faceworkVideo?.renderControls();
  window.faceworkDiagnostics?.renderControls();
}

function renderTrainingPeople() {
  const identities = state.status?.identities ?? [];
  const source = $("training-source").value;
  const target = $("training-target").value;
  for (const [id, previous, other, placeholder] of [["training-source", source, target, "请选择源人物"], ["training-target", target, source, "请选择目标人物"]]) {
    const select = $(id);
    select.replaceChildren(new Option(placeholder, ""));
    for (const identity of identities) {
      const count = Number(identity.count) || 0;
      const option = new Option(`${identity.name} · ${count} 张素材`, identity.id);
      option.disabled = !count || identity.id === other;
      select.add(option);
    }
    if (identities.some((identity) => identity.id === previous)) select.value = previous;
  }
  renderTrainingControls();
}

function renderTrainingControls() {
  const active = isTrainingActive();
  const locked = active || training.busy || state.busy || state.libraryBusy || state.importBusy || isVideoBusy() || isDiagnosticsBusy();
  const identities = state.status?.identities ?? [];
  const source = identities.find((identity) => identity.id === $("training-source").value);
  const target = identities.find((identity) => identity.id === $("training-target").value);
  const validPair = source?.count > 0 && target?.count > 0 && source.id !== target.id;
  const formReady = training.connected && validPair && $("training-name").value.trim() && $("training-steps").validity.valid;
  for (const id of ["training-name", "training-source", "training-target", "training-resolution", "training-batch", "training-steps"]) $(id).disabled = locked;
  $("start-training").disabled = locked || !formReady;
  $("start-training").textContent = training.busy ? "正在提交…" : "开始训练";
  let help = "素材会在创建时固定为本次训练的数据，后续添加照片可用于新的任务。";
  if (!training.loaded) help = "正在读取训练状态…";
  else if (!training.connected) help = "训练服务连接中断，恢复连接后可继续操作。";
  else if (active) help = "已有训练任务占用设备。请先暂停并保存，再创建新任务或处理图片。";
  else if (isVideoBusy()) help = "视频任务正在使用设备，请先暂停并等待保存，再开始训练。";
  else if (isDiagnosticsBusy()) help = "人物试换对比正在处理，请先暂停并等待当前结果保存。";
  else if (state.busy || state.libraryBusy || state.importBusy) help = "请等待当前图片或素材处理完成。";
  else if (identities.filter((identity) => identity.count > 0).length < 2) help = "请先在人物素材库中，为源人物与目标人物分别添加照片。";
  else if (!validPair) help = "请选择两个不同人物的非空素材库。";
  else if (!$("training-name").value.trim()) help = "为这次训练填写一个名称。";
  else if (!$("training-steps").validity.valid) help = "本次训练步数需为 1～100000 的整数。";
  $("training-start-help").textContent = help;

  const job = selectedTrainingJob();
  const jobActive = job && ["preparing", "running", "stopping"].includes(job.state);
  const resumable = job && ["paused", "completed", "failed"].includes(job.state) && Number(job.saved_iteration) > 0;
  $("stop-training").hidden = !jobActive;
  $("stop-training").disabled = training.busy || !training.connected || job?.state === "stopping";
  $("stop-training").textContent = job?.state === "stopping" ? "正在保存…" : "暂停并保存";
  $("training-resume-group").hidden = !resumable;
  $("training-resume-steps").disabled = locked || !training.connected;
  $("resume-training").disabled = locked || !training.connected || !$("training-resume-steps").validity.valid;
  $("use-trained-model").disabled = locked || !training.connected || !job?.model_id;
  $("training-job-select").disabled = training.busy || !training.jobs.length;
}

function lossText(value) { return typeof value === "number" && Number.isFinite(value) ? value.toFixed(5) : "—"; }

function renderTraining() {
  if (!training.jobs.some((job) => job.id === training.selectedId)) training.selectedId = training.active_id || training.jobs[0]?.id || null;
  const signature = JSON.stringify(training.jobs.map((job) => [job.id, job.name, job.state]));
  if (signature !== training.selectorSignature) {
    training.selectorSignature = signature;
    const select = $("training-job-select");
    select.replaceChildren();
    if (!training.jobs.length) select.add(new Option("尚无训练任务", ""));
    for (const job of training.jobs) select.add(new Option(`${job.name} · ${trainingStateNames[job.state] || job.state}`, job.id));
  }
  $("training-job-select").value = training.selectedId || "";
  const job = selectedTrainingJob();
  $("training-empty").hidden = Boolean(job);
  $("training-job-details").hidden = !job;
  $("training-state").textContent = job ? trainingStateNames[job.state] || job.state : "尚无任务";
  $("training-state").className = `subtle-tag${job ? ` training-${job.state}` : ""}`;
  if (job) {
    const iteration = Number(job.iteration) || 0;
    const target = Number(job.target_iteration) || 0;
    const saved = Number(job.saved_iteration) || 0;
    $("training-pair").textContent = job.config?.resolution ? `源：${job.source_name}（${job.source_count} 张） → 目标：${job.target_name}（${job.target_count} 张） · ${job.config.resolution} × ${job.config.resolution} · 批次 ${job.config.batch_size}` : "任务配置不可读取，请检查下方提示。";
    $("training-iteration").textContent = `${iteration.toLocaleString()} / ${target.toLocaleString()} 步`;
    $("training-progress").max = Math.max(1, target);
    $("training-progress").value = Math.min(iteration, target);
    $("training-speed").textContent = job.seconds_per_step > 0 ? `${Number(job.seconds_per_step).toFixed(2)} 秒 / 步` : "等待首个训练步骤";
    $("training-save-status").textContent = saved ? `已保存至第 ${saved.toLocaleString()} 步，模型可在暂停后使用。` : "尚未生成检查点；首次保存后可继续训练和使用模型。";
    for (const [id, key] of [["training-source-loss", "source_loss"], ["training-target-loss", "target_loss"], ["training-mask-loss", "mask_loss"], ["training-total-loss", "total_loss"]]) $(id).textContent = lossText(job.loss?.[key]);
    $("training-job-error").textContent = job.error || "";
    $("training-job-error").hidden = !job.error;
    let actionHelp = "已保存的模型可用于图片换脸，也可以追加步数继续训练。";
    if (["preparing", "running", "stopping"].includes(job.state)) actionHelp = "关闭此页面不会停止训练；停止本地服务前，请先暂停并等待保存完成。";
    else if (!saved) actionHelp = "尚无可恢复的模型。请检查错误信息，调整配置后创建新任务。";
    $("training-action-help").textContent = actionHelp;
  }
  const hasPreview = Boolean(job?.preview_url);
  $("training-preview-empty").hidden = hasPreview;
  $("training-preview-figure").hidden = !hasPreview;
  $("training-preview-step").textContent = hasPreview ? `已保存 ${Number(job.saved_iteration || 0).toLocaleString()} 步` : "等待训练";
  const preview = $("training-preview-image");
  if (hasPreview) {
    const url = `${job.preview_url}${job.preview_url.includes("?") ? "&" : "?"}v=${job.saved_iteration || 0}`;
    if (preview.getAttribute("src") !== url) preview.src = url;
  } else preview.removeAttribute("src");
  updateGPUControls();
}

async function pollTraining() {
  if (training.polling || training.busy) return;
  training.polling = true;
  const version = training.version;
  try {
    const response = await api("/api/training");
    if (version !== training.version) return;
    const previousActive = training.active_id;
    const previousModels = training.jobs.map((job) => `${job.model_id}:${job.saved_iteration}`).join(",");
    training.jobs = Array.isArray(response.jobs) ? response.jobs : [];
    training.active_id = response.active_id || null;
    training.loaded = true;
    training.connected = true;
    $("training-connection-error").hidden = true;
    renderTraining();
    const currentModels = training.jobs.map((job) => `${job.model_id}:${job.saved_iteration}`).join(",");
    if (previousActive !== training.active_id || previousModels !== currentModels) await refreshStatus();
  } catch (error) {
    if (version !== training.version) return;
    training.loaded = true;
    training.connected = false;
    $("training-connection-error").textContent = `无法读取训练状态：${error.message}。将自动重试。`;
    $("training-connection-error").hidden = false;
    renderTrainingControls();
  } finally { training.polling = false; }
}

async function trainingPollingLoop() {
  await pollTraining();
  window.setTimeout(trainingPollingLoop, 2000);
}

async function changeTraining(path, payload) {
  if (training.busy) return;
  clearError();
  training.busy = true;
  training.version += 1;
  updateGPUControls();
  try {
    const response = await api(path, { method: "POST", body: JSON.stringify(payload) });
    if (!response.job?.id) throw new Error("训练服务未返回有效任务。");
    const job = response.job;
    training.jobs = [job, ...training.jobs.filter((entry) => entry.id !== job.id)];
    training.selectedId = job.id;
    if (["preparing", "running", "stopping"].includes(job.state)) training.active_id = job.id;
    else if (training.active_id === job.id) training.active_id = null;
    training.loaded = true;
    training.connected = true;
    renderTraining();
  } catch (error) { showError(error); }
  finally {
    training.busy = false;
    updateGPUControls();
    await pollTraining();
  }
}

async function createTraining(event) {
  event.preventDefault();
  if ($("start-training").disabled || !$("create-training-form").reportValidity()) return;
  await changeTraining("/api/training", {
    name: $("training-name").value.trim(), source_id: $("training-source").value,
    target_id: $("training-target").value, resolution: Number($("training-resolution").value),
    batch_size: Number($("training-batch").value), steps: Number($("training-steps").value),
  });
}

async function stopTraining() {
  const job = selectedTrainingJob();
  if (!job || $("stop-training").disabled) return;
  await changeTraining(`/api/training/${encodeURIComponent(job.id)}/stop`, {});
}

async function resumeTraining() {
  const job = selectedTrainingJob();
  if (!job || $("resume-training").disabled || !$("training-resume-steps").reportValidity()) return;
  await changeTraining(`/api/training/${encodeURIComponent(job.id)}/resume`, { steps: Number($("training-resume-steps").value) });
}

async function useTrainedModel() {
  const job = selectedTrainingJob();
  if (!job?.model_id || $("use-trained-model").disabled) return;
  await refreshStatus();
  if (!state.status?.models?.some((model) => model.id === job.model_id)) { showError("保存的模型尚未出现在模型列表中，请刷新运行状态后重试。"); return; }
  state.modelId = job.model_id;
  state.swapMode = "model";
  $("model-select").value = job.model_id;
  renderModelDescription();
  renderSwapMode();
  clearResult();
  updateSwapButton();
  setPage("workspace");
}

$("import-model-form").addEventListener("submit", importModel);
document.querySelectorAll("[data-page]").forEach((button) => button.addEventListener("click", () => setPage(button.dataset.page)));
window.addEventListener("hashchange", () => setPage(location.hash.slice(1)));
$("dismiss-error").addEventListener("click", clearError);
$("refresh-status").addEventListener("click", refreshStatus);
$("refresh-models").addEventListener("click", refreshStatus);
$("reset-workspace").addEventListener("click", resetWorkspace);
$("target-file").addEventListener("change", (event) => analyzeImage(event.target.files[0]));
$("target-dropzone").addEventListener("keydown", (event) => { if ((event.key === "Enter" || event.key === " ") && !isOperationBusy() && !isTrainingActive() && !training.busy) { event.preventDefault(); $("target-file").click(); } });
for (const name of ["dragenter", "dragover"]) $("target-dropzone").addEventListener(name, (event) => { event.preventDefault(); if (!isOperationBusy() && !isTrainingActive() && !training.busy) $("target-dropzone").classList.add("dragging"); });
for (const name of ["dragleave", "drop"]) $("target-dropzone").addEventListener(name, (event) => { event.preventDefault(); $("target-dropzone").classList.remove("dragging"); });
$("target-dropzone").addEventListener("drop", (event) => { if (!isOperationBusy()) analyzeImage(event.dataTransfer.files[0]); });
$("swap-mode").addEventListener("change", () => { state.swapMode = $("swap-mode").value === "model" ? "model" : "identity"; clearResult(); renderSwapMode(); });
$("source-identity-select").addEventListener("change", () => { state.sourceIdentityId = $("source-identity-select").value; clearResult(); renderSwapMode(); });
$("prepare-source-identity").addEventListener("click", openSourceLibrary);
$("build-identity-profile").addEventListener("click", buildIdentityProfile);
$("use-identity-profile").addEventListener("click", useIdentityProfile);
$("clear-profile-selection").addEventListener("click", () => { if ($("clear-profile-selection").disabled) return; state.profileItems.clear(); renderLibraryItems(); });
$("model-select").addEventListener("change", () => { state.modelId = $("model-select").value; renderModelDescription(); clearResult(); updateSwapButton(); });
for (const id of ["feather", "erode"]) $(id).addEventListener("input", () => { $(`${id}-value`).value = $(id).value; if (!$("result-image").hidden) $("process-help").textContent = "参数已改变，重新生成以应用调整。"; });
$("color-match").addEventListener("change", () => { if (!$("result-image").hidden) $("process-help").textContent = "参数已改变，重新生成以应用调整。"; });
$("swap-button").addEventListener("click", swapImage);
$("create-identity-form").addEventListener("submit", createIdentity);
$("add-library-images").addEventListener("click", () => $("library-files").click());
$("library-files").addEventListener("change", (event) => uploadLibraryFiles(Array.from(event.target.files)));
for (const id of ["download-result", "export-identity"]) $(id).addEventListener("click", (event) => { if ($(id).getAttribute("aria-disabled") === "true") event.preventDefault(); });
$("result-image").addEventListener("error", () => { if ($("result-image").hasAttribute("src")) { showError("无法加载结果图片。请检查本地服务后重新生成。"); clearResult(); } });
$("create-training-form").addEventListener("submit", createTraining);
for (const id of ["training-name", "training-steps", "training-resume-steps"]) $(id).addEventListener("input", renderTrainingControls);
for (const id of ["training-source", "training-target"]) $(id).addEventListener("change", renderTrainingPeople);
$("training-job-select").addEventListener("change", () => { training.selectedId = $("training-job-select").value; renderTraining(); });
$("stop-training").addEventListener("click", stopTraining);
$("resume-training").addEventListener("click", resumeTraining);
$("use-trained-model").addEventListener("click", useTrainedModel);
$("training-preview-image").addEventListener("error", () => { if ($("training-preview-image").hasAttribute("src")) { $("training-preview-empty").hidden = false; $("training-preview-empty").querySelector("strong").textContent = "预览暂时无法加载"; $("training-preview-empty").querySelector("span").textContent = "等待下次保存，或刷新页面后重试。"; $("training-preview-figure").hidden = true; } });
setPage(location.hash.slice(1));
refreshStatus();
trainingPollingLoop();
