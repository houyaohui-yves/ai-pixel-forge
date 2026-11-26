"use strict";

// Video tasks persist on the local server. Only the current form and an upload
// in progress live in this page; media bytes never pass through JSON/base64.
(() => {
  const ACTIVE = new Set(["analyzing", "running", "pausing", "merging"]);
  const STATE_NAMES = { uploading: "正在导入", analyzing: "分析视频中", ready: "等待配置", running: "逐帧处理中", pausing: "正在保存并停止", paused: "已暂停", merging: "正在合成视频", preview_ready: "预览已完成", completed: "成片已完成", failed: "任务失败", canceled: "已取消", interrupted: "上次处理已中断" };
  const REASONS = { no_face: "未检测到人脸", identity_mismatch: "未匹配到目标人物", ambiguous_identity: "候选人物相似，无法确定", low_detection_confidence: "人脸检测不可靠", face_too_small: "目标人脸过小", face_at_edge: "目标人脸部分出画", extreme_pose: "面部偏转过大", geometry_discontinuity: "人物位置突变，需重新确认", invalid_landmarks: "人脸关键点不可靠", review_limit: "待检查区间较多，请复核此范围", unmatched: "未能确定目标人物" };
  const CHUNK_BYTES = 4 * 1024 * 1024;
  const MASK_FIELDS = ["feather", "erode", "mask-top", "mask-bottom", "mask-left", "mask-right"];
  const PERCENT_FIELDS = ["color-strength", "stability"];
  const video = { jobs: [], selectedId: null, activeId: null, loaded: false, connected: false, capabilities: null, pending: false, uploading: false, cancelUpload: false, uploadController: null, polling: false, version: 0, formJobId: null, formHasMedia: false, appliedConfig: "", reference: null, selectedFace: null, sourceSignature: "", selectorSignature: "", faceSignature: "", reviewSignature: "", maskPreview: null, maskSignature: "", maskVisible: false, maskMessage: "" };

  const selectedJob = () => video.jobs.find((job) => job.id === video.selectedId);
  const otherOperation = () => state.busy || state.libraryBusy || state.importBusy || training.busy || isTrainingActive() || Boolean(window.faceworkDiagnostics?.isBusy());
  const activeVideo = () => Boolean(video.activeId || video.jobs.some((job) => ACTIVE.has(job.state)) || ((!video.loaded || !video.connected) && state.status?.video_active));
  const isBusy = () => video.pending || video.uploading || activeVideo();
  const canResume = (job) => Boolean(job?.config && ["paused", "interrupted", "failed"].includes(job.state));
  const configLocked = () => !video.connected || video.pending || video.uploading || otherOperation() || activeVideo() || canResume(selectedJob());
  const jobPath = (job) => `/api/video/${encodeURIComponent(job.id)}`;
  const post = (path, body = {}) => api(path, { method: "POST", body: JSON.stringify(body) });
  const message = (value = "") => { $("video-operation-message").textContent = value; };
  const sourceIdentity = () => state.status?.identities?.find((identity) => identity.id === $("video-source").value);

  function timeText(seconds) {
    if (!Number.isFinite(Number(seconds))) return "—";
    const total = Math.max(0, Number(seconds));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor(total / 60) % 60;
    const remainder = (total % 60).toFixed(1).padStart(4, "0");
    return `${hours ? `${hours}:` : ""}${String(minutes).padStart(2, "0")}:${remainder}`;
  }

  function bytesText(bytes) {
    const size = Math.max(0, Number(bytes) || 0);
    return size >= 1024 ** 3 ? `${(size / 1024 ** 3).toFixed(2)} GiB` : `${(size / 1024 ** 2).toFixed(1)} MiB`;
  }

  function notice(id, value) {
    $(id).textContent = value || "";
    $(id).hidden = !value;
  }

  function upsert(job) {
    if (!job?.id) throw new Error("本地服务未返回视频任务，请刷新后检查。");
    const index = video.jobs.findIndex((entry) => entry.id === job.id);
    if (index < 0) video.jobs.unshift(job);
    else video.jobs[index] = job;
    if (ACTIVE.has(job.state)) video.activeId = job.id;
    else if (video.activeId === job.id) video.activeId = null;
    return job;
  }

  function restoreForm(job) {
    const config = job?.config || {};
    const media = job?.media;
    video.formJobId = job?.id || null;
    video.formHasMedia = Boolean(media);
    video.appliedConfig = JSON.stringify(config);
    video.sourceSignature = "";
    renderSources(config.source_identity_id || "");
    $("video-start").value = config.start ?? 0;
    $("video-end").value = config.end ?? (media ? Math.floor(media.duration * 1000) / 1000 : "");
    $("video-feather").value = config.feather ?? 8;
    $("video-erode").value = config.erode ?? 2;
    $("video-color-match").checked = config.color_match !== false;
    for (const side of ["top", "bottom", "left", "right"]) $("video-mask-" + side).value = config["mask_" + side] ?? 0;
    for (const [name, value] of [["color-strength", config.color_strength ?? 1], ["stability", config.stability ?? 0.5]]) {
      const percent = Math.round(Number(value) * 100);
      $(`video-${name}`).value = percent;
      $(`video-${name}-number`).value = percent;
    }
    clearMaskPreview();
    for (const id of ["video-start", "video-end"]) $(id).max = media?.duration ?? "";
    const referenceMax = media ? Math.max(0, media.duration - 1 / media.fps) : 0;
    $("video-reference-time").max = referenceMax;
    $("video-reference-time").value = job?.reference?.time ?? Math.min(Number(config.start) || 0, referenceMax);
    const audio = $("video-audio");
    audio.replaceChildren(new Option("不保留声音", "-1"));
    if (media?.audio_streams?.length) audio.add(new Option("默认音轨", ""));
    for (const stream of media?.audio_streams || []) {
      audio.add(new Option(`音轨 ${stream.index} · ${[stream.language, stream.codec].filter(Boolean).join(" / ") || "未标注"}`, String(stream.index)));
    }
    audio.value = config.audio_index === -1 ? "-1" : config.audio_index != null ? String(config.audio_index) : media?.audio_streams?.length ? "" : "-1";
    video.reference = job?.reference || null;
    video.selectedFace = video.reference?.id && config.reference_id === video.reference.id && video.reference.faces.some((face) => face.index === config.face_index) ? config.face_index : null;
    video.faceSignature = "";
    $("video-playback-error").hidden = true;
    $("video-original-error").hidden = true;
  }

  function renderSources(preferred) {
    const identities = state.status?.identities || [];
    const job = selectedJob();
    const select = $("video-source");
    const signature = JSON.stringify([identities.map((identity) => [identity.id, identity.name, identity.profile?.ready, identity.profile?.count]), job?.id, job?.config?.source_identity_id, job?.source_name]);
    if (signature !== video.sourceSignature || preferred !== undefined) {
      video.sourceSignature = signature;
      const previous = preferred || select.value;
      select.replaceChildren(new Option("请选择已建立身份档案的人物", ""));
      for (const identity of identities) {
        const ready = identity.profile?.ready === true;
        const option = new Option(`${identity.name} · ${ready ? "身份档案已就绪" : "需建立 / 更新档案"}`, identity.id);
        option.disabled = !ready;
        select.add(option);
      }
      if (job?.config?.source_identity_id && !identities.some((identity) => identity.id === job.config.source_identity_id)) {
        const snapshot = new Option(`${job.source_name || "原人物"} · 本任务身份快照`, job.config.source_identity_id);
        snapshot.disabled = true;
        select.add(snapshot);
      }
      if (Array.from(select.options).some((option) => option.value === previous)) select.value = previous;
    }
    const identity = sourceIdentity();
    $("video-source-help").textContent = identity?.profile?.ready ? `复用 ${identity.name} 的身份档案，任务开始时固定一份本地身份快照。` : canResume(job) ? "继续处理使用任务创建时保存的身份快照。" : "请先在人物素材库添加照片并建立身份档案；这里不需要为每个目标重新训练。";
  }

  function formProblem() {
    const job = selectedJob();
    if (!video.loaded) return "正在读取本地视频任务…";
    if (!video.connected) return "视频服务连接中断，请恢复连接后重试。";
    if (video.pending || video.uploading) return "正在执行当前操作，请稍候。";
    if (otherOperation()) return "请等待图片或素材处理完成；正在训练时，请先暂停并保存。";
    if (activeVideo()) return "已有视频任务正在运行；可以在下方暂停或取消。";
    if (!video.capabilities?.ready) return "视频处理依赖尚未就绪，请查看上方提示。";
    if (!identityEngineReady()) return "人物身份换脸模型尚未就绪，请检查工作台运行状态。";
    if (!job?.media || job.state === "uploading") return "先导入视频并等待分析完成。";
    if (canResume(job)) return "可以继续原任务；若需修改人物或范围，请先清理临时数据，放弃已保存进度。";
    if (!sourceIdentity()?.profile?.ready) return "请选择一个已建立身份档案的源人物。";
    if (!video.reference?.id || video.selectedFace === null) return "读取一张参考画面，并点击要替换的目标人脸。";
    const start = Number($("video-start").value), end = Number($("video-end").value);
    if (!$("video-start").value || !$("video-end").value || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > job.media.duration) return "处理范围需满足：0 ≤ 开始时间 < 结束时间 ≤ 视频时长。";
    if (!["video-start", "video-end"].every((id) => $(id).validity.valid) || maskParameterProblem()) return "请检查时间和融合参数：羽化 0～30、收缩 0～20、四边 −20～20，均填写整数。";
    if (!numericInputValid("video-stability-number") || ($("video-color-match").checked && !numericInputValid("video-color-strength-number"))) return "颜色匹配强度与视频稳定度需为 0～100% 的整数。";
    return "";
  }

  function numericInputValid(id) {
    const input = $(id);
    return input.value !== "" && Number.isFinite(Number(input.value)) && input.validity.valid;
  }

  function maskParameterProblem() {
    return MASK_FIELDS.every((name) => numericInputValid(`video-${name}`)) ? "" : "请填写有效的范围参数：羽化 0～30、收缩 0～20、四边 −20～20，均为整数。";
  }

  function blendOptions() {
    return { feather: Number($("video-feather").value), erode: Number($("video-erode").value), color_match: $("video-color-match").checked, color_strength: Number($("video-color-strength").value) / 100,
      mask_top: Number($("video-mask-top").value), mask_bottom: Number($("video-mask-bottom").value), mask_left: Number($("video-mask-left").value), mask_right: Number($("video-mask-right").value) };
  }

  function currentMaskSignature() {
    // Color matching and temporal smoothing do not change alpha coverage.
    return JSON.stringify([video.selectedId, video.reference?.id, video.selectedFace, ...MASK_FIELDS.map((name) => $(`video-${name}`).value)]);
  }

  function clearMaskPreview(reason = "") {
    video.maskPreview = null;
    video.maskSignature = "";
    video.maskVisible = false;
    video.maskMessage = reason;
  }

  function maskPreviewProblem() {
    if (!video.connected) return "视频服务未连接，请稍后重试。";
    if (video.pending || video.uploading || otherOperation() || activeVideo()) return "请等待当前处理完成，或先暂停任务。";
    if (!selectedJob()?.media || !video.reference?.id || video.selectedFace === null) return "选中目标人脸后，可预览融合覆盖范围，无需先选择源人物。";
    return maskParameterProblem();
  }

  function renderReferenceView() {
    if (video.maskPreview && video.maskSignature !== currentMaskSignature()) clearMaskPreview("范围或目标已改变，旧遮罩已收起。请重新预览替换范围。");
    const validPreview = Boolean(video.maskPreview);
    const showingMask = validPreview && video.maskVisible;
    const referenceUrl = video.reference?.url;
    const url = showingMask ? video.maskPreview.url : referenceUrl;
    const image = $("video-reference-image");
    image.hidden = !url;
    image.alt = showingMask ? "绿色叠加表示目标人脸的融合覆盖比例，不是换脸效果预测" : "用于选择目标人物的视频参考画面";
    if (url && image.getAttribute("src") !== url) image.src = url;
    else if (!url) image.removeAttribute("src");
    $("video-reference-empty").hidden = Boolean(url);
    $("video-reference-original").disabled = !referenceUrl;
    $("video-reference-original").setAttribute("aria-pressed", String(!showingMask));
    $("video-reference-overlay").disabled = !validPreview;
    $("video-reference-overlay").setAttribute("aria-pressed", String(showingMask));
    $("video-mask-legend").hidden = !showingMask;
    $("video-mask-download").hidden = !video.maskPreview?.mask_url;
    if (video.maskPreview?.mask_url) $("video-mask-download").href = video.maskPreview.mask_url;
    else $("video-mask-download").removeAttribute("href");
    const problem = maskPreviewProblem();
    $("video-mask-preview").disabled = Boolean(problem);
    $("video-mask-status").textContent = video.maskMessage || problem || (validPreview ? "范围预览与当前参数一致；可切换原图和遮罩叠加查看。" : "点击预览当前替换范围；只生成遮罩，不执行换脸。调整范围后需重新预览。");
  }

  function renderControls() {
    renderSources();
    const job = selectedJob();
    const pending = video.pending || video.uploading;
    const locked = configLocked();
    const unavailable = !video.connected || pending || otherOperation() || activeVideo();
    $("video-refresh").disabled = video.polling || pending;
    $("video-upload").disabled = unavailable;
    $("video-file").disabled = unavailable;
    $("video-name").disabled = unavailable;
    $("video-upload").textContent = job?.state === "uploading" && job.received > 0 ? "选择同一文件继续导入" : "选择本地视频";
    $("video-job-select").disabled = pending || !video.jobs.length;
    for (const id of ["video-source", "video-start", "video-end", "video-audio", "video-color-match", "video-reference-time", "video-mask-reset", ...MASK_FIELDS.map((name) => `video-${name}`), ...PERCENT_FIELDS.flatMap((name) => [`video-${name}`, `video-${name}-number`])]) $(id).disabled = locked || !job?.media;
    for (const id of ["video-color-strength", "video-color-strength-number"]) $(id).disabled = locked || !job?.media || !$("video-color-match").checked;
    $("video-extract-reference").disabled = locked || !job?.media || !video.capabilities?.ready || state.status?.assets_ready !== true;
    $("video-faces").querySelectorAll("button").forEach((button) => { button.disabled = locked; });
    const problem = formProblem();
    $("video-preview").disabled = Boolean(problem);
    $("video-run").disabled = Boolean(problem);
    $("video-run-help").textContent = problem || "建议先检查最多 10 秒的预览，再处理完整范围。已有预览与成片不会随表单调整自动更新。";
    const retryImport = job && ["uploading", "failed"].includes(job.state) && !job.config && job.received === job.total_bytes;
    $("video-finish-import").hidden = !retryImport;
    $("video-finish-import").disabled = unavailable || !video.capabilities?.ready;
    $("video-pause").hidden = !job || !["running", "merging", "pausing"].includes(job.state);
    $("video-pause").disabled = !video.connected || pending || job?.state === "pausing";
    $("video-pause").textContent = job?.state === "pausing" ? "等待完整片段保存…" : "暂停并保存";
    $("video-resume").hidden = !canResume(job);
    $("video-resume").disabled = unavailable || !identityEngineReady() || !video.capabilities?.ready;
    $("video-cancel").hidden = !job || !["uploading", "analyzing", "running", "merging", "pausing", "paused", "interrupted"].includes(job.state);
    $("video-cancel").disabled = !video.connected || (pending && !video.uploading) || video.cancelUpload || job?.state === "pausing";
    $("video-cleanup").disabled = unavailable || !job;
    $("video-delete").disabled = unavailable || !job;
    renderReferenceView();
  }

  function renderReference(job) {
    const reference = job?.reference || null;
    if (reference?.id !== video.reference?.id) {
      video.reference = reference;
      video.selectedFace = reference?.id && job?.config?.reference_id === reference.id ? job.config.face_index : null;
    }
    const faces = reference?.faces || [];
    if (!faces.some((face) => face.index === video.selectedFace)) video.selectedFace = null;
    const signature = JSON.stringify([reference?.id, faces, video.selectedFace]);
    if (signature !== video.faceSignature) {
      video.faceSignature = signature;
      $("video-faces").replaceChildren();
      for (const face of faces) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `face-card video-face${face.index === video.selectedFace ? " selected" : ""}`;
        button.setAttribute("aria-pressed", String(face.index === video.selectedFace));
        const crop = document.createElement("img");
        crop.src = face.crop_url;
        crop.alt = `目标人脸 ${face.index + 1}`;
        const label = document.createElement("span");
        label.textContent = `人物 ${face.index + 1}${face.index === video.selectedFace ? " · 已选中" : ""}`;
        button.append(crop, label);
        button.title = (face.quality?.warnings || []).join("；") || "点击选择这位目标人物";
        button.addEventListener("click", () => {
          if (configLocked()) return;
          video.selectedFace = face.index;
          renderReference(selectedJob());
          renderControls();
        });
        $("video-faces").append(button);
      }
    }
    const chosen = faces.find((face) => face.index === video.selectedFace);
    $("video-reference-badge").textContent = chosen ? `人物 ${chosen.index + 1} · ${timeText(reference.time)}` : reference ? `${faces.length} 张人脸 · 尚未选择` : "尚未选择";
    $("video-reference-help").textContent = !reference ? "参考画面应包含清晰、无遮挡的目标人物；首版一次替换一个人。" : !faces.length ? "这张画面没有检测到人脸，请换一个时间点重新读取。" : chosen ? ["已固定这位目标人物。", ...(chosen.quality?.warnings || [])].join(" ") : "点击上方人脸缩略图，明确指定需要替换的目标人物。";
    renderReferenceView();
  }

  function setPlayer(id, url, version = "") {
    const player = $(id);
    const key = url ? `${url}|${version}` : "";
    if (player.dataset.mediaKey === key) return;
    player.dataset.mediaKey = key;
    player.pause();
    if (url) player.src = url;
    else player.removeAttribute("src");
    player.load();
  }

  function renderOutputs(job) {
    // A completed rerun replaces the file at the same URL. The state transition
    // clears that player first, so ordinary progress polls never reload media.
    setPlayer("video-original-player", job?.media ? job.input_url : null);
    $("video-original-player").hidden = !job?.media || !job?.input_url;
    for (const kind of ["preview", "result"]) {
      const url = job?.[`${kind}_url`];
      $("video-" + kind + "-wrap").hidden = !url;
      setPlayer(`video-${kind}-player`, url);
      if (url) $(`video-${kind}-download`).href = `${url}?download=1`;
      else $(`video-${kind}-download`).removeAttribute("href");
    }
    $("video-output-empty").hidden = Boolean(job?.preview_url || job?.result_url);
    notice("video-warnings", (job?.warnings || []).join("\n"));
    const intervals = job?.review_intervals || [];
    $("video-review-wrap").hidden = !intervals.length;
    const signature = JSON.stringify([job?.id, intervals, job?.preview_url, job?.result_url, job?.config]);
    if (signature === video.reviewSignature) return;
    video.reviewSignature = signature;
    $("video-review-list").replaceChildren();
    for (const interval of intervals) {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "video-review-item";
      row.textContent = `${timeText(interval.start)} – ${timeText(interval.end)} · ${REASONS[interval.reason] || "需要人工检查"}`;
      row.title = "定位到对应结果；尚无结果时定位到原片";
      row.addEventListener("click", () => {
        const resultKind = job.config?.preview ? "preview" : "result";
        const hasCurrentResult = Boolean(job[`${resultKind}_url`]);
        const player = $(hasCurrentResult ? `video-${resultKind}-player` : "video-original-player");
        if (!player.hasAttribute("src")) return;
        if (!hasCurrentResult) player.closest("details").open = true;
        player.currentTime = Math.max(0, (Number(interval.start) || 0) - (hasCurrentResult ? Number(job.config?.start_frame) / Number(job.media?.fps) || 0 : 0));
        player.scrollIntoView({ behavior: "smooth", block: "center" });
      });
      $("video-review-list").append(row);
    }
  }

  function render() {
    if (!video.jobs.some((job) => job.id === video.selectedId)) video.selectedId = video.activeId || video.jobs[0]?.id || null;
    const signature = JSON.stringify(video.jobs.map((job) => [job.id, job.name, job.state]));
    if (signature !== video.selectorSignature) {
      video.selectorSignature = signature;
      const select = $("video-job-select");
      select.replaceChildren();
      if (!video.jobs.length) select.add(new Option("尚无视频任务", ""));
      for (const job of video.jobs) select.add(new Option(`${job.name} · ${STATE_NAMES[job.state] || job.state}`, job.id));
    }
    $("video-job-select").value = video.selectedId || "";
    const job = selectedJob();
    if (video.formJobId !== (job?.id || null) || (!video.formHasMedia && job?.media) || (ACTIVE.has(job?.state) && JSON.stringify(job?.config || {}) !== video.appliedConfig)) restoreForm(job);
    const media = job?.media;
    $("video-media-info").textContent = media ? `${job.filename} · ${media.width} × ${media.height} · ${timeText(media.duration)} · ${Number(media.fps).toFixed(2)} fps` : job ? `${job.filename} · ${STATE_NAMES[job.state] || job.state}` : "导入后显示时长、尺寸和帧率。";
    $("video-storage-info").textContent = job ? `原片副本 ${bytesText(job.total_bytes)}${job.disk_bytes ? ` · 任务文件约 ${bytesText(job.disk_bytes)}` : ""}` : "";
    $("video-upload-progress-wrap").hidden = job?.state !== "uploading";
    $("video-upload-progress").max = Math.max(1, job?.total_bytes || 0);
    $("video-upload-progress").value = job?.received || 0;
    $("video-upload-progress-text").textContent = job ? `已保存 ${bytesText(job.received)} / ${bytesText(job.total_bytes)}${job.state === "uploading" && !video.uploading && job.received < job.total_bytes ? "；选择同一文件可继续导入。" : ""}` : "";
    $("video-job-state").textContent = job ? STATE_NAMES[job.state] || job.state : "尚无任务";
    const progress = job?.progress || {};
    $("video-processing-progress").max = Math.max(1, progress.total_frames || 0);
    $("video-processing-progress").value = Math.min(progress.completed_frames || 0, progress.total_frames || 0);
    $("video-frame-progress").textContent = progress.total_frames ? `${Number(progress.completed_frames || 0).toLocaleString()} / ${Number(progress.total_frames).toLocaleString()} 帧${job.config?.preview ? " · 短片预览" : ""}` : job ? STATE_NAMES[job.state] || job.state : "等待创建任务";
    $("video-eta").textContent = ACTIVE.has(job?.state) && progress.seconds_per_frame > 0 ? `${Number(progress.seconds_per_frame).toFixed(2)} 秒 / 帧${progress.eta_seconds != null ? ` · 预计剩余 ${timeText(progress.eta_seconds)}` : ""}` : "";
    notice("video-job-error", job?.error);
    $("video-task-note").textContent = job?.state === "pausing" ? "正在结束当前步骤并保存完整片段。状态变为已暂停或已取消后，设备才会释放。" : canResume(job) ? "继续处理会复用已保存片段及本任务身份快照；服务退出后重新打开网页也可继续。" : "任务在本机后台运行。上传完成后，关闭网页不会停止正在执行的任务。";
    notice("video-capability-error", video.loaded && !video.capabilities?.ready ? (video.capabilities?.issues || ["视频处理依赖尚未就绪，请检查本地服务。"]).join("；") : "");
    renderReference(job);
    renderOutputs(job);
    updateGPUControls();
  }

  async function refresh() {
    if (video.polling || video.pending || video.uploading) return;
    video.polling = true;
    const version = video.version;
    renderControls();
    try {
      const response = await api("/api/video");
      if (version !== video.version) return;
      video.jobs = Array.isArray(response.jobs) ? response.jobs : [];
      video.activeId = response.active_id || null;
      video.capabilities = response.capabilities || { ready: false };
      video.loaded = true;
      video.connected = true;
      notice("video-connection-error", "");
      render();
    } catch (error) {
      if (version !== video.version) return;
      video.connected = false;
      notice("video-connection-error", `视频服务连接失败：${error.message}。任务状态暂未更新，正在尝试重新连接。`);
      updateGPUControls();
    } finally {
      video.polling = false;
      renderControls();
    }
  }

  async function pollingLoop() {
    await refresh();
    setTimeout(pollingLoop, 2000);
  }

  async function operation(label, callback) {
    if (video.pending || video.uploading) return;
    video.pending = true;
    video.version++;
    message(label);
    clearError();
    updateGPUControls();
    try {
      await callback();
      message("");
    } catch (error) {
      message(error.message || String(error));
    } finally {
      video.pending = false;
      render();
      void refresh();
    }
  }

  async function upload(file) {
    if (!file || isBusy() || otherOperation() || !video.connected) return;
    if (!/\.(mp4|mov)$/i.test(file.name) || !file.size) { message("请选择非空的 MP4 或 MOV 视频文件。"); return; }
    let job = selectedJob();
    const matchingUpload = job?.state === "uploading" && job.filename === file.name && job.total_bytes === file.size;
    if (matchingUpload && job.received > 0 && !window.confirm(`将从 ${bytesText(job.received)} 处继续导入「${job.name}」。请确认刚选择的是同一份原始文件；同名但内容不同的文件应创建新任务。`)) return;
    video.uploading = true;
    video.cancelUpload = false;
    video.version++;
    message("正在将视频分块保存到本机工作区…");
    updateGPUControls();
    try {
      job = matchingUpload ? (await api(jobPath(job))).job : (await post("/api/video/uploads", { name: $("video-name").value.trim(), filename: file.name, size: file.size })).job;
      upsert(job);
      video.selectedId = job.id;
      render();
      while (job.received < file.size && !video.cancelUpload) {
        const end = Math.min(job.received + CHUNK_BYTES, file.size);
        video.uploadController = new AbortController();
        const response = await api(`${jobPath(job)}/upload?offset=${job.received}`, { method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: file.slice(job.received, end), signal: video.uploadController.signal });
        if (response.received !== end || response.job?.received !== end) throw new Error("服务端返回了不一致的导入进度，请刷新任务后重试。");
        job = upsert(response.job);
        render();
      }
      if (!video.cancelUpload) {
        message("视频已保存，正在启动格式与时长分析…");
        job = upsert((await post(`${jobPath(job)}/import`)).job);
        message("已开始分析视频，完成后可读取参考画面。");
      }
    } catch (error) {
      if (!video.cancelUpload) message(`导入未完成：${error.message}。已保存的部分保留在任务中，可选择同一文件继续。`);
    } finally {
      video.uploadController = null;
      if (video.cancelUpload && job?.id) {
        try { upsert((await post(`${jobPath(job)}/cancel`)).job); message("已取消导入。任务文件仍保留，可在文件管理中删除。"); }
        catch (error) { message(`取消失败：${error.message}，请刷新后重试。`); }
      }
      video.uploading = false;
      video.cancelUpload = false;
      $("video-file").value = "";
      render();
      void refresh();
    }
  }

  async function extractReference() {
    if ($("video-extract-reference").disabled) return;
    const job = selectedJob();
    const time = Number($("video-reference-time").value);
    if (!$("video-reference-time").value || !$("video-reference-time").validity.valid || !Number.isFinite(time)) { message("请输入视频范围内的参考时间，最后一帧之前的时间更可靠。"); return; }
    await operation("正在读取参考画面并检测人脸…", async () => {
      video.selectedFace = null;
      const response = await post(`${jobPath(job)}/reference`, { time });
      job.reference = response.reference;
      video.reference = response.reference;
      video.faceSignature = "";
      render();
    });
  }

  async function start(preview) {
    const problem = formProblem();
    if (problem) { message(problem); return; }
    if (!$("video-config-form").reportValidity()) return;
    const job = selectedJob();
    const audio = $("video-audio").value;
    const payload = { source_identity_id: $("video-source").value, reference_id: video.reference.id, face_index: video.selectedFace, start: Number($("video-start").value), end: Number($("video-end").value), preview, ...blendOptions(), stability: Number($("video-stability").value) / 100, audio_index: audio === "" ? null : Number(audio) };
    await operation(preview ? "正在准备短片预览…" : "正在准备完整范围处理…", async () => { upsert((await post(`${jobPath(job)}/run`, payload)).job); });
  }

  async function previewMask() {
    if (maskPreviewProblem()) return;
    const job = selectedJob();
    const signature = currentMaskSignature();
    const payload = { reference_id: video.reference.id, face_index: video.selectedFace, ...blendOptions() };
    await operation("正在生成参考画面的替换范围…", async () => {
      const { preview } = await post(`${jobPath(job)}/mask-preview`, payload);
      if (signature !== currentMaskSignature()) return;
      if (!preview?.url || !preview.mask_url || preview.reference_id !== payload.reference_id || preview.face_index !== payload.face_index) throw new Error("遮罩预览与当前目标不一致，请重新预览。");
      video.maskPreview = preview;
      video.maskSignature = signature;
      video.maskVisible = true;
      video.maskMessage = "";
      renderReferenceView();
    });
  }

  async function action(name) {
    if ($(`video-${name}`).disabled) return;
    const job = selectedJob();
    if (!job) return;
    if (name === "cancel" && video.uploading) {
      video.cancelUpload = true;
      video.uploadController?.abort();
      message("正在停止导入…");
      renderControls();
      return;
    }
    if (name === "cleanup" && !window.confirm(`清理「${job.name}」的临时片段和检查点？\n\n原片副本、身份快照、预览和成片会保留。暂停、中断或失败任务会失去已有处理进度，之后需重新处理。`)) return;
    if (name === "delete" && !window.confirm(`删除「${job.name}」及其全部任务文件？\n\n将删除工作区中的原片副本、身份快照、预览、成片和临时数据。此操作无法撤销；您原先选择的外部视频文件不会被修改。`)) return;
    await operation("正在提交任务操作…", async () => {
      if (name === "delete") {
        await api(jobPath(job), { method: "DELETE" });
        video.jobs = video.jobs.filter((entry) => entry.id !== job.id);
        video.selectedId = null;
      } else {
        upsert((await post(`${jobPath(job)}/${name}`)).job);
        if (name === "cleanup") video.formJobId = null;
      }
    });
  }

  window.faceworkVideo = { isBusy, renderControls };
  // Explanations remain available even when processing locks the input fields.
  const blendHelpButtons = [...document.querySelectorAll("[data-blend-help]")];
  function closeBlendHelp() {
    for (const button of blendHelpButtons) {
      button.setAttribute("aria-expanded", "false");
      $(button.dataset.blendHelp).hidden = true;
    }
  }
  for (const button of blendHelpButtons) button.addEventListener("click", () => {
    const opening = button.getAttribute("aria-expanded") !== "true";
    closeBlendHelp();
    button.setAttribute("aria-expanded", String(opening));
    $(button.dataset.blendHelp).hidden = !opening;
  });
  document.querySelector(".video-blend").addEventListener("keydown", (event) => {
    if (event.key !== "Escape") return;
    const opened = blendHelpButtons.find((button) => button.getAttribute("aria-expanded") === "true");
    if (!opened) return;
    event.preventDefault();
    closeBlendHelp();
    opened.focus();
  });
  $("video-refresh").addEventListener("click", () => { void refresh(); });
  $("video-upload").addEventListener("click", () => { $("video-file").value = ""; $("video-file").click(); });
  $("video-file").addEventListener("change", (event) => { void upload(event.target.files[0]); });
  $("video-job-select").addEventListener("change", () => {
    if (video.pending || video.uploading) return;
    video.selectedId = $("video-job-select").value;
    message("");
    render();
  });
  $("video-finish-import").addEventListener("click", () => {
    if ($("video-finish-import").disabled) return;
    const job = selectedJob();
    void operation("正在分析已导入视频…", async () => { upsert((await post(`${jobPath(job)}/import`)).job); });
  });
  $("video-extract-reference").addEventListener("click", extractReference);
  $("video-config-form").addEventListener("submit", (event) => { event.preventDefault(); void start(false); });
  $("video-preview").addEventListener("click", () => { void start(true); });
  $("video-mask-preview").addEventListener("click", () => { void previewMask(); });
  $("video-reference-original").addEventListener("click", () => { video.maskVisible = false; renderReferenceView(); });
  $("video-reference-overlay").addEventListener("click", () => { video.maskVisible = true; renderReferenceView(); });
  $("video-mask-reset").addEventListener("click", () => {
    if (configLocked()) return;
    for (const side of ["top", "bottom", "left", "right"]) $("video-mask-" + side).value = 0;
    renderControls();
  });
  for (const name of PERCENT_FIELDS) {
    const slider = $(`video-${name}`), input = $(`video-${name}-number`);
    slider.addEventListener("input", () => { input.value = slider.value; renderControls(); });
    input.addEventListener("input", () => {
      if (numericInputValid(input.id)) slider.value = input.value;
      renderControls();
    });
  }
  for (const id of ["video-source", "video-start", "video-end", "video-audio", "video-color-match", ...MASK_FIELDS.map((name) => `video-${name}`)]) $(id).addEventListener("input", renderControls);
  for (const name of ["pause", "resume", "cancel", "cleanup", "delete"]) $(`video-${name}`).addEventListener("click", () => { void action(name); });
  $("video-original-player").addEventListener("error", () => { $("video-original-error").hidden = !$("video-original-player").hasAttribute("src"); });
  for (const id of ["video-preview-player", "video-result-player"]) $(id).addEventListener("error", () => { if ($(id).hasAttribute("src")) $("video-playback-error").hidden = false; });
  $("video-reference-image").addEventListener("error", () => { if ($("video-reference-image").hasAttribute("src")) $("video-reference-help").textContent = "参考画面暂时无法加载，请检查本地服务后重新读取。"; });
  render();
  void pollingLoop();
})();
