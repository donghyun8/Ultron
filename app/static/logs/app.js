const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const messages = document.querySelector("#messages");
const refreshButton = document.querySelector("#refresh-button");

const history = [];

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

function setText(id, value) {
  const element = document.querySelector(`#${id}`);
  if (element) element.textContent = value;
}

function emptyNode(text) {
  const node = document.createElement("div");
  node.className = "empty";
  node.textContent = text;
  return node;
}

function renderStatusList(targetId, counts) {
  const target = document.querySelector(`#${targetId}`);
  target.innerHTML = "";
  const entries = Object.entries(counts || {});
  if (!entries.length) {
    target.appendChild(emptyNode("표시할 로그가 없습니다."));
    return;
  }

  for (const [status, count] of entries) {
    const row = document.createElement("div");
    row.className = "status-row";
    row.innerHTML = `<span>${status}</span><strong>${count}</strong>`;
    target.appendChild(row);
  }
}

function renderRecentUsers(users) {
  const target = document.querySelector("#recent-users");
  target.innerHTML = "";
  if (!users || users.length === 0) {
    target.appendChild(emptyNode("최근 인증 성공 유저가 없습니다."));
    return;
  }

  for (const user of users) {
    const item = document.createElement("div");
    item.className = "list-item";
    const score = user.score === null || user.score === undefined
      ? "-"
      : Number(user.score).toFixed(3);
    const aux = user.aux_feature_check;
    const auxScore = aux && aux.score !== null && aux.score !== undefined
      ? Number(aux.score).toFixed(2)
      : "-";
    const auxText = aux
      ? `보조지표 ${aux.decision || "-"} / ${auxScore}`
      : "보조지표 없음";
    item.innerHTML = `
      <div class="list-item-top">
        <span class="item-title">${user.user_id}</span>
        <span class="badge">score ${score}</span>
      </div>
      <span class="item-sub">${auxText}</span>
      <span class="item-meta">${formatTime(user.requested_at)}</span>
    `;
    target.appendChild(item);
  }
}

function renderRecentCommands(commands) {
  const target = document.querySelector("#recent-commands");
  target.innerHTML = "";
  if (!commands || commands.length === 0) {
    target.appendChild(emptyNode("최근 명령 로그가 없습니다."));
    return;
  }

  for (const command of commands) {
    const item = document.createElement("div");
    item.className = "list-item";
    const badgeClass = command.success ? "badge" : "badge fail";
    const title = command.original_text || "(텍스트 없음)";
    const candidate = command.candidate_command || "-";
    item.innerHTML = `
      <div class="list-item-top">
        <span class="item-title">${title}</span>
        <span class="${badgeClass}">${command.status}</span>
      </div>
      <span class="item-sub">${candidate} / ${command.role || "-"}</span>
      <span class="item-meta">${formatTime(command.requested_at)}</span>
    `;
    target.appendChild(item);
  }
}

async function loadSummary() {
  try {
    const response = await fetch("/api/log-chat/summary", { cache: "no-store" });
    if (!response.ok) throw new Error(`요약 요청 실패: ${response.status}`);
    const data = await response.json();

    setText("recognition-total", data.cards.recognition_total);
    setText("recognized-total", data.cards.recognized_total);
    setText("command-total", data.cards.command_total);
    setText("command-success-rate", `${data.cards.command_success_rate}%`);
    setText("aux-feature-suspicious-total", data.cards.aux_feature_suspicious_total);
    setText("last-updated", `마지막 갱신 ${new Date().toLocaleString("ko-KR")}`);

    renderRecentUsers(data.recent_users);
    renderRecentCommands(data.recent_commands);
    renderStatusList("recognition-status", data.recognition_status_counts);
    renderStatusList("command-status", data.command_status_counts);
  } catch (error) {
    setText("last-updated", `요약 로딩 실패: ${error.message}`);
  }
}

function addMessage(role, content) {
  const row = document.createElement("div");
  row.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = content;

  row.appendChild(bubble);
  messages.appendChild(row);
  messages.scrollTop = messages.scrollHeight;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const message = input.value.trim();
  if (!message) return;

  input.value = "";
  input.disabled = true;
  form.querySelector("button").disabled = true;

  addMessage("user", message);
  history.push({ role: "user", content: message });

  try {
    const response = await fetch("/api/log-chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, history: history.slice(-8) }),
    });

    if (!response.ok) throw new Error(`요청 실패: ${response.status}`);

    const data = await response.json();
    const answer = data.answer || "응답이 비어 있습니다.";
    addMessage("assistant", answer);
    history.push({ role: "assistant", content: answer });
    await loadSummary();
  } catch (error) {
    addMessage("assistant", `오류가 발생했습니다.\n${error.message}`);
  } finally {
    input.disabled = false;
    form.querySelector("button").disabled = false;
    input.focus();
  }
});

refreshButton.addEventListener("click", loadSummary);
loadSummary();
