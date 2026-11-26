"use strict";

// Keep the established page/bridge identifiers so images, video and training
// share device admission. The screen now compares actual results, not metrics.
(() => {
  const ACTIVE = new Set(["running", "pausing"]);
  const STATES = { running: "正在逐张生成", pausing: "正在保存并暂停", paused: "已暂停", interrupted: "上次已中断，可继续", completed: "全部生成完成", completed_with_errors: "已完成，部分图片失败", failed: "生成未完成" };
  const comparison = { pending: false, uploading: false, cancelUpload: false, controller: null, jobs: [], activeId: null, selectedId: null, loaded: false, connected: false, polling: false, version: 0, targets: [], selectedPeople: new Set(), readyBefore: new Set(), videoJobs: [], videoId: "", frame: 0, full: false, peopleSignature: "", videoSignature: "", targetsSignature: "", historySignature: "", gallerySignature: "", uploadJobId: null };
  const post = (url, body = {}) => api(url, { method: "POST", body: JSON.stringify(body) });
  const jobPath = (job) => `/api/comparisons/${encodeURIComponent(job.id)}`;
  const current = () => comparison.jobs.find((job) => job.id === comparison.selectedId);
  const videoJob = () => comparison.videoJobs.find((job) => job.id === comparison.videoId);
  const people = () => state.status?.identities || [];
  const selectedPeople = () => people().filter((person) => person.profile?.ready && comparison.selectedPeople.has(person.id));
  const active = () => Boolean(comparison.activeId || comparison.jobs.some((job) => ACTIVE.has(job.state)) || (!comparison.connected && state.status?.comparison_active));
  const isBusy = () => comparison.pending || comparison.uploading || active();
  const otherOperation = () => state.busy || state.libraryBusy || state.importBusy || training.busy || isTrainingActive() || Boolean(window.faceworkVideo?.isBusy());
  const locked = () => isBusy() || otherOperation();
  const node = (tag, text, className) => { const element = document.createElement(tag); if (text != null) element.textContent = String(text); if (className) element.className = className; return element; };
  const timeText = (time) => `${Number(time).toFixed(2)} 秒`;
  const selectedTargets = () => comparison.targets.filter((target) => target.enabled);
  const say = (text = "", error = false) => { $("comparison-message").textContent = text; $("comparison-message").classList.toggle("is-error", error); };
  function upsert(job) { const index = comparison.jobs.findIndex((entry) => entry.id === job.id); if (index < 0) comparison.jobs.unshift(job); else comparison.jobs[index] = job; if (ACTIVE.has(job.state)) comparison.activeId = job.id; else if (comparison.activeId === job.id) comparison.activeId = null; return job; }
  function setImage(image, url) { if (url && image.getAttribute("src") !== url) image.src = url; else if (!url) image.removeAttribute("src"); image.hidden = !url; }
  function picture(url, alt, className) { const image = node("img", null, className); image.src = url; image.alt = alt; image.loading = "lazy"; return image; }
  function lightbox(url, label) { setImage($("comparison-lightbox-image"), url); $("comparison-lightbox-label").textContent = label; if (!$("comparison-lightbox").open) $("comparison-lightbox").showModal(); }
  function clickablePicture(url, label, className) { const button = node("button", null, "comparison-image-button"); button.type = "button"; button.setAttribute("aria-label", `放大：${label}`); button.append(picture(url, label, className)); button.addEventListener("click", () => lightbox(url, label)); return button; }
  function clearFrames(message = "") { comparison.targets = []; if (message) say(message); renderControls(); }

  function renderPeople() {
    const identities = people(), ready = new Set(identities.filter((person) => person.profile?.ready).map((person) => person.id));
    for (const id of ready) if (!comparison.readyBefore.has(id)) comparison.selectedPeople.add(id);
    for (const id of comparison.selectedPeople) if (!ready.has(id)) comparison.selectedPeople.delete(id);
    comparison.readyBefore = ready;
    const signature = JSON.stringify(identities.map((person) => [person.id, person.name, person.count, person.profile?.ready, person.profile?.state, comparison.selectedPeople.has(person.id)]));
    if (signature !== comparison.peopleSignature) {
      comparison.peopleSignature = signature;
      const holder = $("comparison-people"); holder.replaceChildren();
      for (const person of identities) {
        const label = node("label", null, "comparison-person"); const input = node("input"); input.type = "checkbox"; input.value = person.id; input.checked = comparison.selectedPeople.has(person.id); input.dataset.ready = String(Boolean(person.profile?.ready));
        const text = node("span"); text.append(node("strong", person.name), node("small", person.profile?.ready ? `可试换 · ${person.profile.count} 张身份素材` : !person.count ? "没有照片，请先添加素材" : person.profile?.state === "stale" ? "身份档案需更新" : "需要先建立身份档案"));
        input.addEventListener("change", () => { if (locked()) { input.checked = comparison.selectedPeople.has(person.id); return; } if (input.checked) comparison.selectedPeople.add(person.id); else comparison.selectedPeople.delete(person.id); renderControls(); });
        label.append(input, text); holder.append(label);
      }
    }
    const buildable = identities.filter((person) => person.count > 0 && !person.profile?.ready);
    $("comparison-build-profiles").hidden = !buildable.length;
    $("comparison-build-help").hidden = !buildable.length;
    $("comparison-build-profiles").textContent = `为 ${buildable.length} 位未就绪人物建立身份档案`;
    $("comparison-selected-count").textContent = `${selectedPeople().length} 位已选择`;
    $("comparison-people-help").textContent = identities.length ? `已就绪 ${ready.size} / ${identities.length} 位。默认选中已就绪人物，也可以只试其中几位。` : "素材库还没有人物。先进入人物素材库，创建人物并添加照片。";
  }

  function renderVideos() {
    const signature = JSON.stringify(comparison.videoJobs.map((job) => [job.id, job.name, job.state, Boolean(job.media)]));
    if (signature !== comparison.videoSignature) {
      comparison.videoSignature = signature; const select = $("comparison-video-job"); select.replaceChildren(new Option("请选择已导入的视频", ""));
      for (const job of comparison.videoJobs) { const option = new Option(`${job.name || job.filename}${job.media ? "" : ` · ${job.state === "analyzing" ? "正在分析" : "尚未完成导入"}`}`, job.id); option.disabled = !job.media; select.add(option); }
      select.value = comparison.videoId;
    }
    const job = videoJob(), player = $("comparison-player"), url = job?.media ? job.input_url : null;
    if ((player.getAttribute("src") || null) !== url) { player.pause(); setImage(player, url); player.load(); $("comparison-player-error").hidden = true; }
    $("comparison-video-info").textContent = job?.media ? `${job.name || job.filename} · ${timeText(job.media.duration)}。可播放视频并用当前时刻设置范围。` : job ? `${job.name || job.filename} · ${job.error || (job.state === "analyzing" ? "正在分析视频，请稍候…" : "尚未完成导入")}` : "MP4 / MOV。上传完成后选择时间范围。";
    for (const id of ["comparison-start", "comparison-end"]) $(id).max = job?.media?.duration ?? "";
  }

  function rangeProblem() {
    const job = videoJob(), start = Number($("comparison-start").value), end = Number($("comparison-end").value), count = Number($("comparison-count").value);
    if (!job?.media) return "先上传视频或选择已经导入的视频。";
    if (!$("comparison-start").value || !$("comparison-end").value || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > job.media.duration) return "时间范围需满足：0 ≤ 开始 < 结束 ≤ 视频时长。";
    if (!Number.isInteger(count) || count < 1 || count > 5) return "一次可抽取 1～5 帧。";
    return "";
  }

  function renderTargets() {
    const signature = JSON.stringify(comparison.targets.map((target) => [target.reference.id || target.reference.image_id, target.enabled, target.faceIndex, target.reference.faces]));
    if (signature !== comparison.targetsSignature) {
      comparison.targetsSignature = signature; const holder = $("comparison-targets"); holder.replaceChildren();
      for (const [index, target] of comparison.targets.entries()) {
        const card = node("article", null, `comparison-target-card${target.enabled ? "" : " excluded"}`), ref = target.reference;
        const heading = node("div", null, "comparison-target-heading"); heading.append(node("strong", ref.time == null ? "目标照片" : `画面 ${index + 1} · ${timeText(ref.time)}`));
        if (comparison.targets.length > 1 || ref.time != null) { const label = node("label", null, "comparison-check"), checkbox = node("input"); checkbox.type = "checkbox"; checkbox.checked = target.enabled; checkbox.dataset.targetControl = "true"; checkbox.addEventListener("change", () => { if (locked()) { checkbox.checked = target.enabled; return; } target.enabled = checkbox.checked; renderControls(); }); label.append(checkbox, node("span", "参与试换")); heading.append(label); }
        card.append(heading, clickablePicture(ref.url, ref.time == null ? "目标照片" : `目标 ${timeText(ref.time)}`, "comparison-target-image"));
        const faces = node("div", null, "comparison-face-list");
        for (const face of ref.faces || []) { const button = node("button", null, `face-card${target.faceIndex === face.index ? " selected" : ""}`); button.type = "button"; button.dataset.targetControl = "true"; button.setAttribute("aria-pressed", String(target.faceIndex === face.index)); if (face.crop_url) button.append(picture(face.crop_url, `候选人脸 ${face.index + 1}`)); button.append(node("span", `人脸 ${face.index + 1}${target.faceIndex === face.index ? " · 已选择" : ""}`)); button.addEventListener("click", () => { if (locked() || !target.enabled) return; target.faceIndex = face.index; renderControls(); }); faces.append(button); }
        card.append(faces, node("p", !ref.faces?.length ? "未检测到人脸。请换一张照片、调整抽帧范围，或取消此帧。" : target.faceIndex == null ? "请点选准备被替换的人物。每帧都需选中同一个目标人物。" : ref.faces.length === 1 ? "检测到一张脸，已选中。请核对是否为预期人物。" : "只替换已选中的这一位。", "field-help")); holder.append(card);
      }
    }
    $("comparison-target-help").textContent = comparison.targets.length ? `本次使用 ${selectedTargets().length} 张目标画面。视频中的多个人物需要逐帧点选，不按人脸序号自动对应。` : $("comparison-kind").value === "video" ? "先选时间范围并抽帧，再逐张确认目标人物。" : "先选目标照片，再指定准备被替换的人。";
  }

  function inputProblem() {
    if (!comparison.connected) return "正在连接本地服务，请稍候或刷新。";
    if (comparison.pending || comparison.uploading) return "当前操作尚未完成，请稍候。";
    if (active()) return "已有对比任务正在生成，请完成或暂停后再开始。";
    if (otherOperation()) return "请先等待图片处理完成，或暂停训练 / 视频任务。";
    if (!identityEngineReady()) return "本地通用换脸模型尚未就绪，请查看图片换脸页的模型提示。";
    if (!selectedTargets().length) return "请先选择至少一张目标画面。";
    if (selectedTargets().some((target) => target.faceIndex == null)) return "请为每张参与试换的画面点选目标人脸，或取消不用的画面。";
    if (!selectedPeople().length) return "请至少选择一位身份档案已就绪的人物。";
    return "";
  }

  function renderHistory() {
    const signature = JSON.stringify(comparison.jobs.map((job) => [job.id, job.name, job.state]));
    if (signature !== comparison.historySignature) { comparison.historySignature = signature; const select = $("comparison-history"); select.replaceChildren(new Option("选择本地对比任务", "")); for (const job of comparison.jobs) select.add(new Option(`${job.name || "人物试换对比"} · ${STATES[job.state] || job.state} · ${new Date(job.created_at).toLocaleString()}`, job.id)); }
    $("comparison-history").value = comparison.selectedId || "";
  }

  function renderControls() {
    renderPeople(); renderVideos(); renderTargets(); renderHistory();
    const disabled = locked();
    for (const id of ["comparison-kind", "comparison-photo-upload", "comparison-photo-file", "comparison-video-upload", "comparison-video-file", "comparison-video-job", "comparison-start", "comparison-end", "comparison-count", "comparison-select-all", "comparison-select-none", "comparison-build-profiles"]) $(id).disabled = disabled;
    for (const id of ["comparison-set-start", "comparison-set-end"]) $(id).disabled = disabled || !videoJob()?.media || !Number.isFinite($("comparison-player").duration);
    $("comparison-open-library").disabled = disabled;
    $("comparison-people").querySelectorAll("input").forEach((input) => { input.disabled = disabled || input.dataset.ready !== "true"; });
    $("comparison-targets").querySelectorAll("[data-target-control]").forEach((input) => { input.disabled = disabled; });
    $("comparison-photo-input").hidden = $("comparison-kind").value !== "image";
    $("comparison-video-input").hidden = $("comparison-kind").value !== "video";
    $("comparison-extract").disabled = disabled || Boolean(rangeProblem());
    $("comparison-range-help").textContent = rangeProblem() || "在所选范围内均匀抽取画面，然后由你确认每帧目标人物。";
    $("comparison-refresh").disabled = comparison.pending || comparison.uploading;
    $("comparison-upload-cancel").hidden = !comparison.uploading;
    $("comparison-upload-cancel").disabled = comparison.cancelUpload;
    const amount = selectedPeople().length * selectedTargets().length;
    $("comparison-work-count").textContent = `${selectedPeople().length} 位人物 × ${selectedTargets().length} 张画面 = ${amount} 张试换结果`;
    const problem = inputProblem(); $("comparison-generate").disabled = Boolean(problem); $("comparison-generate-help").textContent = problem || "准备好了，按同一设置为每位人物生成试换图。";
    $("comparison-history").disabled = comparison.pending || comparison.uploading || !comparison.jobs.length;
    const job = current(); $("comparison-delete").disabled = comparison.pending || comparison.uploading || !job || ACTIVE.has(job.state);
    $("comparison-pause").hidden = !job || !ACTIVE.has(job.state); $("comparison-pause").disabled = comparison.pending || job?.state === "pausing"; $("comparison-pause").textContent = job?.state === "pausing" ? "正在暂停…" : "暂停";
    $("comparison-resume").hidden = !job || !["paused", "interrupted", "failed", "completed_with_errors"].includes(job.state); $("comparison-resume").disabled = disabled || !comparison.connected; $("comparison-resume").textContent = job?.state === "completed_with_errors" ? "重试失败图片" : "继续生成";
    $("comparison-gallery").querySelectorAll(".comparison-favorite").forEach((button) => { button.disabled = comparison.pending || comparison.uploading; });
  }

  function renderResults() {
    const job = current(); $("comparison-results").hidden = !job; $("comparison-empty").hidden = Boolean(job);
    if (!job) { comparison.gallerySignature = ""; return; }
    $("comparison-job-name").textContent = job.name || "人物试换对比";
    const progress = job.progress || {}, done = Number(progress.done) || 0, total = Number(progress.total) || 0, failed = Number(progress.failed) || 0;
    $("comparison-progress-text").textContent = `${STATES[job.state] || job.state} · 已处理 ${done} / ${total} 张${failed ? ` · ${failed} 张失败，可稍后重试` : ""}`;
    $("comparison-progress").max = total || 1; $("comparison-progress").value = done;
    $("comparison-job-error").textContent = job.error || ""; $("comparison-job-error").hidden = !job.error;
    const targets = job.targets || []; if (!targets.some((target) => target.index === comparison.frame)) comparison.frame = targets[0]?.index ?? 0;
    const target = targets.find((item) => item.index === comparison.frame);
    const signature = JSON.stringify([job.id, job.updated_at, job.candidates, job.favorite_ids, comparison.frame, comparison.full, $("comparison-favorites-only").checked]);
    if (signature === comparison.gallerySignature) return; comparison.gallerySignature = signature;
    const tabs = $("comparison-frame-tabs"); tabs.replaceChildren();
    for (const item of targets) { const button = node("button", null, "comparison-frame-tab"); button.type = "button"; button.setAttribute("aria-pressed", String(item.index === comparison.frame)); if (item.crop_url || item.url) button.append(picture(item.crop_url || item.url, item.label)); button.append(node("span", item.time == null ? `目标 ${item.index + 1}` : timeText(item.time))); button.addEventListener("click", () => { comparison.frame = item.index; renderResults(); renderControls(); }); tabs.append(button); }
    $("comparison-view-face").setAttribute("aria-pressed", String(!comparison.full)); $("comparison-view-full").setAttribute("aria-pressed", String(comparison.full));
    const originalUrl = comparison.full ? target?.url : target?.crop_url || target?.url; setImage($("comparison-original-image"), originalUrl); $("comparison-original-image").dataset.fullUrl = target?.url || ""; $("comparison-original-label").textContent = target?.label || "目标画面";
    const holder = $("comparison-gallery"); holder.replaceChildren(); const candidates = (job.candidates || []).filter((candidate) => !$("comparison-favorites-only").checked || job.favorite_ids?.includes(candidate.identity_id));
    if (!candidates.length) holder.append(node("p", "还没有标记人物。关闭“只看我标记的人物”，即可查看全部。", "comparison-empty"));
    for (const candidate of candidates) {
      const result = candidate.results?.find((item) => item.target_index === comparison.frame), favorite = job.favorite_ids?.includes(candidate.identity_id);
      const card = node("article", null, `comparison-result-card${favorite ? " favorite" : ""}`), heading = node("div", null, "comparison-card-heading"); heading.append(node("h3", candidate.name));
      const mark = node("button", favorite ? "★ 已标记" : "☆ 标记", "comparison-favorite"); mark.type = "button"; mark.setAttribute("aria-pressed", String(Boolean(favorite))); mark.addEventListener("click", () => favoritePerson(job, candidate.identity_id, !favorite)); heading.append(mark); card.append(heading);
      const images = node("div", null, "comparison-pair"); const source = node("figure"); if (candidate.source_url) source.append(clickablePicture(candidate.source_url, `${candidate.name} · 人物素材`)); source.append(node("figcaption", "人物素材")); images.append(source);
      const output = node("figure");
      if (result?.state === "completed" && result.result_url) { output.append(clickablePicture(comparison.full ? result.result_url : result.crop_url || result.result_url, `${candidate.name} · 试换结果`), node("figcaption", "试换结果")); }
      else { output.append(node("div", result?.state === "failed" ? "这张未生成成功" : result?.state === "running" ? "正在生成…" : "等待生成", `comparison-result-placeholder${result?.state === "failed" ? " is-error" : ""}`)); }
      images.append(output); card.append(images);
      if (result?.error) card.append(node("p", result.error, "field-help is-error"));
      if (result?.state === "completed") { const link = node("a", "保存完整结果", "text-button"); link.href = result.result_url; link.download = `facework-${candidate.identity_id}-${comparison.frame}.png`; card.append(link); if (result.warnings?.length) { const detail = node("details", null, "comparison-result-note"); detail.append(node("summary", "本张处理提示"), node("p", result.warnings.join("；"), "field-help")); card.append(detail); } }
      holder.append(card);
    }
  }

  async function operation(label, callback, compute = false) {
    if (comparison.pending || comparison.uploading) return;
    if (compute && (active() || otherOperation())) { say("请等待当前处理完成，或先暂停正在运行的任务。", true); return; }
    comparison.pending = true; comparison.version++; say(label); updateGPUControls();
    try { await callback(); }
    catch (error) { say(error.message || String(error), true); }
    finally { comparison.pending = false; comparison.version++; renderResults(); updateGPUControls(); void poll(); }
  }

  async function poll() {
    if (comparison.polling || comparison.pending || comparison.uploading) return; comparison.polling = true; const version = comparison.version;
    try {
      const [list, videos] = await Promise.all([api("/api/comparisons"), api("/api/video")]);
      if (version !== comparison.version) return;
      comparison.jobs = Array.isArray(list.jobs) ? list.jobs : []; comparison.activeId = list.active_id || null; comparison.videoJobs = Array.isArray(videos.jobs) ? videos.jobs : []; comparison.connected = true;
      if (!comparison.loaded) { comparison.selectedId = comparison.activeId || comparison.jobs[0]?.id || null; comparison.loaded = true; }
      if (comparison.selectedId && !comparison.jobs.some((job) => job.id === comparison.selectedId)) comparison.selectedId = comparison.activeId || comparison.jobs[0]?.id || null;
      $("comparison-connection-error").hidden = true;
      if (comparison.uploadJobId && videoJob()?.media && !$("comparison-end").value) $("comparison-end").value = Math.min(5, videoJob().media.duration).toFixed(3);
      renderResults(); updateGPUControls();
    } catch (error) { comparison.connected = false; $("comparison-connection-error").textContent = `连接中断：${error.message}。任务仍保存在本机，请恢复服务后刷新。`; $("comparison-connection-error").hidden = false; updateGPUControls(); }
    finally { comparison.polling = false; }
  }
  async function pollingLoop() { await poll(); setTimeout(pollingLoop, 2000); }
  async function refresh() { if (comparison.pending || comparison.uploading) return; await refreshStatus(); await poll(); say("人物素材和本地任务已刷新。"); }

  async function uploadPhoto(file) {
    if (!file || locked()) return;
    await operation("正在读取目标照片并检测人脸…", async () => {
      clearFrames(); $("comparison-photo-name").textContent = file.name; const ref = await post("/api/analyze", { image: await imageBase64(file) });
      comparison.targets = [{ descriptor: { kind: "image", image_id: ref.image_id }, reference: ref, enabled: true, faceIndex: ref.faces?.length === 1 ? ref.faces[0].index : null }]; say(ref.faces?.length ? "目标照片已准备好，请核对要替换的人。" : "未检测到人脸，请更换目标照片。", !ref.faces?.length);
    }, true); $("comparison-photo-file").value = "";
  }

  function selectVideo(id) {
    comparison.videoId = id; clearFrames(); const job = videoJob(); $("comparison-start").value = "0"; $("comparison-end").value = job?.media ? Math.min(5, job.media.duration).toFixed(3) : ""; renderControls();
  }

  async function uploadVideo(file) {
    if (!file || locked()) return;
    if (!/\.(mp4|mov)$/i.test(file.name) || !file.size) { say("请选择非空 MP4 / MOV 视频。", true); return; }
    comparison.uploading = true; comparison.cancelUpload = false; comparison.version++; clearFrames(); updateGPUControls(); let job = null;
    try {
      job = (await post("/api/video/uploads", { name: file.name.replace(/\.[^.]+$/, "") + " · 选角对比", filename: file.name, size: file.size })).job;
      comparison.videoJobs.unshift(job); comparison.uploadJobId = job.id; selectVideo(job.id);
      while (job.received < file.size) {
        if (comparison.cancelUpload) throw new Error("已取消导入");
        const end = Math.min(job.received + 4 * 1024 * 1024, file.size); comparison.controller = new AbortController();
        say(`正在导入视频 ${Math.round(job.received / file.size * 100)}%…`);
        const response = await api(`/api/video/${job.id}/upload?offset=${job.received}`, { method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: file.slice(job.received, end), signal: comparison.controller.signal });
        if (response.received !== end || response.job?.received !== end) throw new Error("视频导入进度不一致，请在视频页检查该任务。"); job = response.job;
      }
      if (comparison.cancelUpload) throw new Error("已取消导入");
      say("视频已上传，正在读取时长和格式…"); job = (await post(`/api/video/${job.id}/import`)).job;
      while (job.state === "analyzing") { await new Promise((resolve) => setTimeout(resolve, 800)); if (comparison.cancelUpload) throw new Error("已取消导入"); job = (await api(`/api/video/${job.id}`)).job; }
      if (!job.media) throw new Error(job.error || "视频分析未完成，可到视频页重试。");
      comparison.videoJobs = [job, ...comparison.videoJobs.filter((entry) => entry.id !== job.id)]; selectVideo(job.id); say("视频已就绪。播放或输入开始、结束时间，再抽取几帧。 ");
    } catch (error) {
      if (comparison.cancelUpload && job?.id) { try { await post(`/api/video/${job.id}/cancel`); } catch { /* Preserve the task for the video page to manage. */ } say("导入已取消，已上传文件留在视频任务中，可在视频页删除。"); }
      else say(`导入未完成：${error.message}。已上传的部分保留在视频任务中。`, true);
    } finally { comparison.controller = null; comparison.uploading = false; comparison.uploadJobId = null; comparison.version++; $("comparison-video-file").value = ""; renderControls(); updateGPUControls(); void poll(); }
  }

  async function extractFrames() {
    if (locked() || rangeProblem()) return; const job = videoJob(), payload = { start: Number($("comparison-start").value), end: Number($("comparison-end").value), count: Number($("comparison-count").value) };
    await operation("正在抽取目标画面并检测人脸…", async () => {
      clearFrames(); const response = await post(`/api/video/${job.id}/comparison-frames`, payload);
      comparison.targets = (response.references || []).map((ref) => ({ descriptor: { kind: "video", job_id: job.id, reference_id: ref.id }, reference: ref, enabled: true, faceIndex: ref.faces?.length === 1 ? ref.faces[0].index : null }));
      if (!comparison.targets.length) throw new Error("没有抽取到画面，请调整时间范围重试。"); say("画面已抽取。请逐张核对目标人物；不需要的画面可以取消参与。");
    }, true);
  }

  async function buildProfiles() {
    if (locked()) return; const candidates = people().filter((person) => person.count > 0 && !person.profile?.ready);
    await operation("正在为人物建立身份档案…", async () => { const failures = []; let done = 0; for (const person of candidates) { say(`正在建档 ${done + 1} / ${candidates.length}：${person.name}`); try { await post(`/api/identities/${person.id}/profile`); } catch (error) { failures.push(`${person.name}：${error.message}`); } done++; } await refreshStatus(); say(failures.length ? `已完成建档尝试。以下人物需处理：\n${failures.join("\n")}` : "人物档案已就绪，已加入本次试换选择。", Boolean(failures.length)); }, true);
  }

  async function generate() {
    const problem = inputProblem(); if (problem) { say(problem, true); return; }
    const targets = selectedTargets().map((target) => ({ ...target.descriptor, face_index: target.faceIndex })), identityIds = selectedPeople().map((person) => person.id);
    const title = $("comparison-kind").value === "video" ? `${videoJob()?.name || "视频"} ${$("comparison-start").value}–${$("comparison-end").value}秒` : $("comparison-photo-name").textContent || "目标照片";
    const name = `${title.slice(0, 65)} · ${identityIds.length}人 × ${targets.length}图`;
    await operation("正在创建人物试换对比…", async () => { const { job } = await post("/api/comparisons", { name, targets, identity_ids: identityIds }); upsert(job); comparison.selectedId = job.id; comparison.frame = 0; $("comparison-favorites-only").checked = false; say("已开始逐张生成，可在下方看图，也可以暂停后继续。"); }, true);
  }
  async function control(action) { const job = current(); if (!job || comparison.pending || comparison.uploading) return; if (action === "resume" && (active() || otherOperation())) return; await operation(action === "pause" ? "正在请求暂停…" : "正在恢复生成…", async () => { upsert((await post(`${jobPath(job)}/${action}`)).job); say(action === "pause" ? "将在当前图片完成后暂停，已生成结果保留。" : "已继续生成。"); }, action === "resume"); }
  async function favoritePerson(job, id, selected) { if (comparison.pending || comparison.uploading) return; await operation("正在保存人物标记…", async () => { upsert((await post(`${jobPath(job)}/favorite`, { identity_id: id, selected })).job); say(selected ? "已标记这个人物，可切换其他时刻继续比较。" : "已取消标记。"); }); }
  async function deleteJob() { const job = current(); if (!job || comparison.pending || comparison.uploading || ACTIVE.has(job.state)) return; if (!window.confirm(`删除「${job.name || "人物试换对比"}」及其结果图片？\n人物素材、上传原图和视频任务会保留。`)) return; await operation("正在删除这次对比…", async () => { await api(jobPath(job), { method: "DELETE" }); comparison.jobs = comparison.jobs.filter((entry) => entry.id !== job.id); comparison.selectedId = comparison.jobs[0]?.id || null; say("这次对比已删除，原始素材仍保留。"); }); }

  window.faceworkDiagnostics = { isBusy, renderControls };
  $("comparison-refresh").addEventListener("click", refresh);
  $("comparison-open-library").addEventListener("click", () => setPage("library"));
  $("comparison-kind").addEventListener("change", () => { if (!locked()) clearFrames("目标类型已改变，请重新准备画面。下方已有结果仍对应原任务。"); });
  for (const kind of ["photo", "video"]) { $(`comparison-${kind}-upload`).addEventListener("click", () => $(`comparison-${kind}-file`).click()); $(`comparison-${kind}-file`).addEventListener("change", (event) => { void (kind === "photo" ? uploadPhoto(event.target.files[0]) : uploadVideo(event.target.files[0])); }); }
  $("comparison-upload-cancel").addEventListener("click", () => { comparison.cancelUpload = true; comparison.controller?.abort(); renderControls(); });
  $("comparison-video-job").addEventListener("change", () => { if (!locked()) selectVideo($("comparison-video-job").value); });
  $("comparison-player").addEventListener("loadedmetadata", renderControls);
  $("comparison-player").addEventListener("error", () => { $("comparison-player-error").hidden = !$("comparison-player").hasAttribute("src"); });
  for (const side of ["start", "end"]) { $(`comparison-set-${side}`).addEventListener("click", () => { if (locked()) return; $(`comparison-${side}`).value = $("comparison-player").currentTime.toFixed(3); clearFrames(); }); $(`comparison-${side}`).addEventListener("input", () => { if (!locked()) clearFrames(); }); }
  $("comparison-count").addEventListener("change", () => { if (!locked()) clearFrames(); });
  $("comparison-extract").addEventListener("click", extractFrames);
  $("comparison-select-all").addEventListener("click", () => { if (!locked()) { comparison.selectedPeople = new Set(people().filter((person) => person.profile?.ready).map((person) => person.id)); renderControls(); } });
  $("comparison-select-none").addEventListener("click", () => { if (!locked()) { comparison.selectedPeople.clear(); renderControls(); } });
  $("comparison-build-profiles").addEventListener("click", buildProfiles);
  $("comparison-generate").addEventListener("click", generate);
  $("comparison-history").addEventListener("change", () => { if (comparison.pending || comparison.uploading) return; comparison.selectedId = $("comparison-history").value || null; comparison.frame = 0; $("comparison-favorites-only").checked = false; renderResults(); renderControls(); });
  $("comparison-pause").addEventListener("click", () => control("pause")); $("comparison-resume").addEventListener("click", () => control("resume")); $("comparison-delete").addEventListener("click", deleteJob);
  for (const [id, full] of [["comparison-view-face", false], ["comparison-view-full", true]]) $(id).addEventListener("click", () => { comparison.full = full; renderResults(); renderControls(); });
  $("comparison-favorites-only").addEventListener("change", () => { renderResults(); renderControls(); });
  $("comparison-original-image").tabIndex = 0; $("comparison-original-image").setAttribute("role", "button"); $("comparison-original-image").addEventListener("click", () => { const image = $("comparison-original-image"); if (image.src) lightbox(image.src, "目标原图"); }); $("comparison-original-image").addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); $("comparison-original-image").click(); } });
  $("comparison-lightbox").addEventListener("click", (event) => { if (event.target === $("comparison-lightbox")) $("comparison-lightbox").close(); });
  renderControls(); void pollingLoop();
})();
