const resultBox = document.querySelector("#result-box");
const statusLine = document.querySelector("#status-line");
const refreshButton = document.querySelector("#refresh-button");
const searchInput = document.querySelector("#search-input");
const roleFilter = document.querySelector("#role-filter");
const faceFilter = document.querySelector("#face-filter");
const faceImageInput = document.querySelector("#face-image-input");
const facePreview = document.querySelector("#face-preview");
const annotationCanvas = document.querySelector("#annotation-canvas");
const boxLayer = document.querySelector("#box-layer");
const featureType = document.querySelector("#feature-type");
const featureNote = document.querySelector("#feature-note");
const annotationList = document.querySelector("#annotation-list");
const auxFeatureJson = document.querySelector("#aux-feature-json");
const clearAnnotationsButton = document.querySelector("#clear-annotations-button");

const roles = ["user", "superuser", "viewer"];
const featureLabels = {
  mole: "점",
  scar: "흉터",
  tattoo: "문신",
  eye_shape: "눈 모양/처짐",
  skin_mark: "피부 특징",
  other: "기타",
};
const grid = { cols: 10, rows: 10 };
let annotations = [];
let dragStart = null;
let previewUrl = null;

function setStatus(text) {
  statusLine.textContent = text;
}

function showResult(data) {
  resultBox.textContent = JSON.stringify(data, null, 2);
}

function formatTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("ko-KR", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function makeEmpty(text) {
  const node = document.createElement("div");
  node.className = "empty";
  node.textContent = text;
  return node;
}

function makeBadge(text, variant = "") {
  const node = document.createElement("span");
  node.className = variant ? `badge ${variant}` : "badge";
  node.textContent = text;
  return node;
}

function makeMeta(text) {
  const node = document.createElement("span");
  node.className = "row-meta";
  node.textContent = text;
  return node;
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await response.json()
    : { detail: await response.text() };
  if (!response.ok) throw body;
  return body;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function pointerToNorm(event) {
  const rect = facePreview.getBoundingClientRect();
  const x = clamp((event.clientX - rect.left) / rect.width, 0, 1);
  const y = clamp((event.clientY - rect.top) / rect.height, 0, 1);
  return { x, y };
}

function cellsForBox(box) {
  const startCol = clamp(Math.floor(box.x * grid.cols), 0, grid.cols - 1);
  const endCol = clamp(Math.floor((box.x + box.w) * grid.cols), 0, grid.cols - 1);
  const startRow = clamp(Math.floor(box.y * grid.rows), 0, grid.rows - 1);
  const endRow = clamp(Math.floor((box.y + box.h) * grid.rows), 0, grid.rows - 1);
  const cells = [];
  for (let row = startRow; row <= endRow; row += 1) {
    for (let col = startCol; col <= endCol; col += 1) {
      cells.push(`${String.fromCharCode(65 + col)}${row + 1}`);
    }
  }
  return cells;
}

function normalizeBox(start, end) {
  const x = Math.min(start.x, end.x);
  const y = Math.min(start.y, end.y);
  const w = Math.abs(start.x - end.x);
  const h = Math.abs(start.y - end.y);
  return {
    x: Number(x.toFixed(4)),
    y: Number(y.toFixed(4)),
    w: Number(w.toFixed(4)),
    h: Number(h.toFixed(4)),
  };
}

function annotationPayload() {
  return {
    schema_version: "aux_feature_annotation.v1",
    grid,
    image_size: {
      width: facePreview.naturalWidth || 0,
      height: facePreview.naturalHeight || 0,
    },
    annotations: annotations.map((item) => ({
      client_id: item.client_id,
      feature_type: item.feature_type,
      note: item.note,
      bbox_norm: item.bbox_norm,
      grid_cells: item.grid_cells,
    })),
  };
}

function updateAuxFeatureJson() {
  auxFeatureJson.value = annotations.length
    ? JSON.stringify(annotationPayload())
    : "";
}

function renderAnnotations() {
  boxLayer.innerHTML = "";
  annotationList.innerHTML = "";

  for (const item of annotations) {
    const box = document.createElement("button");
    box.type = "button";
    box.className = "feature-box";
    box.style.left = `${item.bbox_norm.x * 100}%`;
    box.style.top = `${item.bbox_norm.y * 100}%`;
    box.style.width = `${item.bbox_norm.w * 100}%`;
    box.style.height = `${item.bbox_norm.h * 100}%`;
    box.textContent = item.index;
    box.title = `${item.label}: ${item.note || "-"}`;
    boxLayer.appendChild(box);

    const row = document.createElement("div");
    row.className = "annotation-row";

    const text = document.createElement("div");
    text.className = "annotation-text";
    const title = document.createElement("strong");
    title.textContent = `${item.index}. ${item.label}`;
    const meta = document.createElement("span");
    meta.textContent = `${item.grid_cells.join(", ")} / ${item.note || "설명 없음"}`;
    text.appendChild(title);
    text.appendChild(meta);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "small-button danger-button";
    remove.textContent = "삭제";
    remove.addEventListener("click", () => {
      annotations = annotations.filter((target) => target.client_id !== item.client_id);
      annotations = annotations.map((target, index) => ({
        ...target,
        index: index + 1,
      }));
      renderAnnotations();
    });

    row.appendChild(text);
    row.appendChild(remove);
    annotationList.appendChild(row);
  }

  if (!annotations.length) {
    annotationList.appendChild(makeEmpty("등록된 보조 특징 박스가 없습니다."));
  }
  updateAuxFeatureJson();
}

function addAnnotation(box) {
  if (box.w < 0.015 || box.h < 0.015) return;
  const type = featureType.value || "other";
  const note = featureNote.value.trim();
  const annotation = {
    index: annotations.length + 1,
    client_id: `feature-${Date.now()}-${annotations.length + 1}`,
    feature_type: type,
    label: featureLabels[type] || "기타",
    note,
    bbox_norm: box,
    grid_cells: cellsForBox(box),
  };
  annotations.push(annotation);
  featureNote.value = "";
  renderAnnotations();
}

faceImageInput.addEventListener("change", () => {
  const file = faceImageInput.files && faceImageInput.files[0];
  annotations = [];
  dragStart = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  if (!file) {
    facePreview.removeAttribute("src");
    annotationCanvas.classList.remove("has-image");
    renderAnnotations();
    return;
  }
  previewUrl = URL.createObjectURL(file);
  facePreview.src = previewUrl;
  annotationCanvas.classList.add("has-image");
  renderAnnotations();
});

annotationCanvas.addEventListener("pointerdown", (event) => {
  if (!annotationCanvas.classList.contains("has-image")) return;
  event.preventDefault();
  dragStart = pointerToNorm(event);
});

annotationCanvas.addEventListener("pointerup", (event) => {
  if (!dragStart || !annotationCanvas.classList.contains("has-image")) return;
  event.preventDefault();
  const end = pointerToNorm(event);
  addAnnotation(normalizeBox(dragStart, end));
  dragStart = null;
});

clearAnnotationsButton.addEventListener("click", () => {
  annotations = [];
  renderAnnotations();
});

async function loadUsers() {
  const params = new URLSearchParams({
    search: searchInput.value.trim(),
    role: roleFilter.value,
    face: faceFilter.value,
  });
  const response = await fetch(`/api/admin/users?${params}`, { cache: "no-store" });
  const data = await parseResponse(response);
  renderUsers(data.users || []);
}

function renderUsers(users) {
  const target = document.querySelector("#user-list");
  target.innerHTML = "";
  if (!users.length) {
    target.appendChild(makeEmpty("조회된 사용자가 없습니다."));
    return;
  }

  for (const user of users) {
    const row = document.createElement("div");
    row.className = "user-row";

    const top = document.createElement("div");
    top.className = "row-top";
    const title = document.createElement("span");
    title.className = "row-title";
    title.textContent = user.user_id;
    top.appendChild(title);
    top.appendChild(makeBadge(user.face_registered ? "얼굴 등록" : "얼굴 미등록", user.face_registered ? "" : "gray"));

    const meta = document.createElement("div");
    meta.className = "row-meta-grid";
    meta.appendChild(makeMeta(`생성 ${formatTime(user.created_at)}`));
    meta.appendChild(makeMeta(`얼굴 ${user.face_registered_at ? formatTime(user.face_registered_at) : "-"}`));
    meta.appendChild(makeMeta(`보조지표 ${user.aux_feature_count || 0}개`));

    const actions = document.createElement("div");
    actions.className = "user-actions";
    const roleSelect = document.createElement("select");
    roleSelect.setAttribute("aria-label", `${user.user_id} 권한`);
    for (const role of roles) {
      const option = document.createElement("option");
      option.value = role;
      option.textContent = role;
      roleSelect.appendChild(option);
    }
    roleSelect.value = user.role;

    const saveButton = document.createElement("button");
    saveButton.type = "button";
    saveButton.className = "small-button";
    saveButton.textContent = "저장";
    saveButton.addEventListener("click", () => updateUserRole(user.user_id, roleSelect.value, saveButton));

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "small-button danger-button";
    deleteButton.textContent = "삭제";
    deleteButton.addEventListener("click", () => deleteUser(user.user_id, deleteButton));

    actions.appendChild(roleSelect);
    actions.appendChild(saveButton);
    actions.appendChild(deleteButton);
    row.appendChild(top);
    row.appendChild(meta);
    row.appendChild(actions);
    target.appendChild(row);
  }
}

function summarizeAuxCheck(check) {
  if (!check) return "";
  const score = check.score === null || check.score === undefined
    ? "-"
    : Number(check.score).toFixed(2);
  return ` / 보조 ${check.decision || "-"} ${score}`;
}

async function loadActivity() {
  const response = await fetch("/api/admin/activity", { cache: "no-store" });
  const data = await parseResponse(response);
  renderActivity(data);
}

function renderActivity(data) {
  const target = document.querySelector("#activity-list");
  target.innerHTML = "";
  const rows = [
    ...(data.recognition_logs || []).map((item) => ({
      type: "인증",
      title: item.status,
      meta: `${formatTime(item.requested_at)} / score ${item.score ?? "-"}${summarizeAuxCheck(item.aux_feature_check)}`,
      success: item.status === "recognized",
    })),
    ...(data.command_logs || []).map((item) => ({
      type: "명령",
      title: item.original_text || item.status,
      meta: `${item.candidate_command || "-"} / ${formatTime(item.requested_at)}`,
      success: item.success,
    })),
  ].slice(0, 10);

  if (!rows.length) {
    target.appendChild(makeEmpty("최근 처리 로그가 없습니다."));
    return;
  }

  for (const item of rows) {
    const row = document.createElement("div");
    row.className = "activity-row";
    const top = document.createElement("div");
    top.className = "row-top";
    const title = document.createElement("span");
    title.className = "row-title";
    title.textContent = item.title;
    top.appendChild(title);
    top.appendChild(makeBadge(item.type, item.success ? "" : "fail"));
    row.appendChild(top);
    row.appendChild(makeMeta(item.meta));
    target.appendChild(row);
  }
}

async function refreshAll() {
  try {
    await Promise.all([loadUsers(), loadActivity()]);
    setStatus(`마지막 갱신 ${new Date().toLocaleString("ko-KR")}`);
  } catch (error) {
    setStatus("조회 실패");
    showResult(error);
  }
}

async function submitJsonForm(form, url, payload) {
  const button = form.querySelector("button[type='submit']");
  button.disabled = true;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await parseResponse(response);
    showResult(data);
    await refreshAll();
  } catch (error) {
    showResult(error);
  } finally {
    button.disabled = false;
  }
}

async function submitFormData(form, url, formData) {
  const button = form.querySelector("button[type='submit']");
  button.disabled = true;
  try {
    const response = await fetch(url, {
      method: "POST",
      body: formData,
    });
    const data = await parseResponse(response);
    showResult(data);
    await refreshAll();
  } catch (error) {
    showResult(error);
  } finally {
    button.disabled = false;
  }
}

async function updateUserRole(userId, role, button) {
  button.disabled = true;
  try {
    const response = await fetch(`/users/${encodeURIComponent(userId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ role }),
    });
    const data = await parseResponse(response);
    showResult(data);
    await refreshAll();
  } catch (error) {
    showResult(error);
  } finally {
    button.disabled = false;
  }
}

async function deleteUser(userId, button) {
  const confirmed = window.confirm(
    `${userId} 사용자를 삭제할까요?\n얼굴 등록 데이터는 삭제되고, 기존 로그는 사용자 참조만 제거한 뒤 보존됩니다.`
  );
  if (!confirmed) return;

  button.disabled = true;
  try {
    const response = await fetch(`/users/${encodeURIComponent(userId)}`, {
      method: "DELETE",
    });
    const data = await parseResponse(response);
    showResult(data);
    await refreshAll();
  } catch (error) {
    showResult(error);
  } finally {
    button.disabled = false;
  }
}

document.querySelector("#create-user-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const formData = new FormData(form);
  submitJsonForm(form, "/users", {
    user_id: formData.get("user_id"),
    role: formData.get("role"),
  });
});

document.querySelector("#face-register-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  updateAuxFeatureJson();
  const formData = new FormData(form);
  const userId = String(formData.get("user_id") || "").trim();
  formData.delete("user_id");
  submitFormData(form, `/users/${encodeURIComponent(userId)}/face`, formData);
});

document.querySelector("#face-auth-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  submitFormData(form, "/auth/face", new FormData(form));
});

document.querySelector("#command-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const formData = new FormData(form);
  submitJsonForm(form, "/commands/process", {
    user_id: formData.get("user_id"),
    text: formData.get("text"),
  });
});

refreshButton.addEventListener("click", refreshAll);
searchInput.addEventListener("input", loadUsers);
roleFilter.addEventListener("change", loadUsers);
faceFilter.addEventListener("change", loadUsers);

renderAnnotations();
refreshAll();
