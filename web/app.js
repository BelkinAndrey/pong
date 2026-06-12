const state = {
  ws: null,
  mode: "human",
  currentAction: 0,
  actions: {},
  reconnectTimer: null,
  releaseTimer: null,
};

const els = {
  connectionStatus: document.querySelector("#connectionStatus"),
  modePill: document.querySelector("#modePill"),
  runPill: document.querySelector("#runPill"),
  envPill: document.querySelector("#envPill"),
  canvas: document.querySelector("#gameCanvas"),
  overlay: document.querySelector("#canvasOverlay"),
  actionValue: document.querySelector("#actionValue"),
  episodeReward: document.querySelector("#episodeReward"),
  totalSteps: document.querySelector("#totalSteps"),
  episodes: document.querySelector("#episodes"),
  averageReward: document.querySelector("#averageReward"),
  lastReward: document.querySelector("#lastReward"),
  wins: document.querySelector("#wins"),
  losses: document.querySelector("#losses"),
  elapsed: document.querySelector("#elapsed"),
  stopReason: document.querySelector("#stopReason"),
  modeButtons: document.querySelectorAll(".mode-button"),
  startResetButton: document.querySelector("#startResetButton"),
  trainTakeover: document.querySelector("#trainTakeover"),
  gameSpeed: document.querySelector("#gameSpeed"),
  gameSpeedValue: document.querySelector("#gameSpeedValue"),
  testEpisodes: document.querySelector("#testEpisodes"),
  seedInput: document.querySelector("#seedInput"),
  meanReturnValue: document.querySelector("#meanReturnValue"),
  returnChart: document.querySelector("#returnChart"),
};

const ctx = els.canvas.getContext("2d");
const chartCtx = els.returnChart.getContext("2d");

function connect() {
  const protocol = window.location.protocol === "https:" ? "wss" : "ws";
  state.ws = new WebSocket(`${protocol}://${window.location.host}/ws`);

  state.ws.addEventListener("open", () => {
    setStatus("Connected");
    configureSession();
  });

  state.ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.snapshot) {
      renderSnapshot(message.snapshot);
    }
    if (message.type === "test_result" && message.result) {
      renderTestResult(message.result);
    }
    if (message.frame) {
      drawFrame(message.frame);
    }
    if (message.message) {
      setStatus(`Connected - ${message.message}`);
    }
  });

  state.ws.addEventListener("close", () => {
    setStatus("Disconnected");
    els.envPill.textContent = "offline";
    els.overlay.textContent = "Disconnected";
    els.overlay.classList.remove("hidden");
    window.clearTimeout(state.reconnectTimer);
    state.reconnectTimer = window.setTimeout(connect, 1200);
  });
}

function send(message) {
  if (!state.ws || state.ws.readyState !== WebSocket.OPEN) {
    return;
  }
  state.ws.send(JSON.stringify(message));
}

function configureSession() {
  const runMode = state.mode === "human" ? "manual" : state.mode === "train" ? "infinite" : "plan";
  send({
    type: "configure",
    mode: state.mode,
    run_mode: runMode,
    test_episodes: Number(els.testEpisodes.value),
    seed: Number(els.seedInput.value),
    game_speed: Number(els.gameSpeed.value),
    train_keyboard_takeover: els.trainTakeover.checked,
  });
  updateModeButtons();
  updateSpeedLabel();
}

function drawFrame(dataUrl) {
  const image = new Image();
  image.onload = () => {
    ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
    ctx.drawImage(image, 0, 0, els.canvas.width, els.canvas.height);
    els.overlay.classList.add("hidden");
  };
  image.src = dataUrl;
}

function renderSnapshot(snapshot) {
  state.actions = snapshot.actions || state.actions;
  els.modePill.textContent = snapshot.mode;
  els.runPill.textContent = snapshot.running ? "running" : "paused";
  els.envPill.textContent = snapshot.env_status.ready ? "env ready" : "env error";
  els.startResetButton.textContent = snapshot.running ? "Reset" : "Start";
  els.actionValue.textContent = state.actions[String(snapshot.last_action)] || String(snapshot.last_action);

  const stats = snapshot.stats;
  els.episodeReward.textContent = stats.episode_reward;
  els.totalSteps.textContent = stats.total_steps;
  els.episodes.textContent = stats.episodes;
  els.averageReward.textContent = stats.average_reward;
  els.lastReward.textContent = stats.last_episode_reward;
  els.wins.textContent = stats.wins;
  els.losses.textContent = stats.losses;
  els.elapsed.textContent = `${stats.elapsed_seconds}s`;
  els.stopReason.textContent = snapshot.stop_reason || "none";

  if (snapshot.config) {
    els.trainTakeover.checked = Boolean(snapshot.config.train_keyboard_takeover);
    els.gameSpeed.value = snapshot.config.game_speed;
    updateSpeedLabel();
  }

  if (snapshot.test_metrics) {
    renderTestMetrics(snapshot.test_metrics);
  }

  if (snapshot.env_status.ready) {
    setStatus("Connected");
  } else {
    setStatus(`Connected - ${snapshot.env_status.message}`);
    els.overlay.textContent = snapshot.env_status.message;
    els.overlay.classList.remove("hidden");
  }
}

function renderTestResult(result) {
  if (Array.isArray(result.return_history)) {
    renderTestMetrics({
      mean_episodic_return: result.mean_episodic_return,
      return_history: result.return_history,
    });
  } else if (typeof result.reward === "number") {
    renderTestMetrics({
      mean_episodic_return: result.reward,
      return_history: [result.reward],
    });
  }
}

function renderTestMetrics(metrics) {
  const mean = Number(metrics.mean_episodic_return || 0);
  els.meanReturnValue.textContent = mean.toFixed(2);
  drawReturnChart(metrics.return_history || []);
}

function drawReturnChart(values) {
  const width = els.returnChart.width;
  const height = els.returnChart.height;
  chartCtx.clearRect(0, 0, width, height);
  chartCtx.fillStyle = "#101416";
  chartCtx.fillRect(0, 0, width, height);
  chartCtx.strokeStyle = "#343d42";
  chartCtx.lineWidth = 1;

  for (let i = 1; i < 4; i += 1) {
    const y = (height / 4) * i;
    chartCtx.beginPath();
    chartCtx.moveTo(0, y);
    chartCtx.lineTo(width, y);
    chartCtx.stroke();
  }

  if (!values.length) {
    chartCtx.fillStyle = "#9aa7ad";
    chartCtx.font = "13px sans-serif";
    chartCtx.fillText("No test episodes yet", 14, height / 2);
    return;
  }

  const minValue = Math.min(...values, 0);
  const maxValue = Math.max(...values, 1);
  const range = maxValue - minValue || 1;
  const xStep = values.length > 1 ? width / (values.length - 1) : width;

  chartCtx.strokeStyle = "#d8b35a";
  chartCtx.lineWidth = 2;
  chartCtx.beginPath();
  values.forEach((value, index) => {
    const x = values.length > 1 ? index * xStep : width / 2;
    const y = height - ((value - minValue) / range) * (height - 18) - 9;
    if (index === 0) {
      chartCtx.moveTo(x, y);
    } else {
      chartCtx.lineTo(x, y);
    }
  });
  chartCtx.stroke();

  chartCtx.fillStyle = "#60c2a4";
  values.forEach((value, index) => {
    const x = values.length > 1 ? index * xStep : width / 2;
    const y = height - ((value - minValue) / range) * (height - 18) - 9;
    chartCtx.beginPath();
    chartCtx.arc(x, y, 2.5, 0, Math.PI * 2);
    chartCtx.fill();
  });
}

function setStatus(message) {
  els.connectionStatus.textContent = message;
}

function updateModeButtons() {
  els.modeButtons.forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === state.mode);
  });
}

function updateSpeedLabel() {
  els.gameSpeedValue.textContent = `${els.gameSpeed.value} steps/s`;
}

function setAction(action) {
  window.clearTimeout(state.releaseTimer);
  if (state.currentAction === action) {
    return;
  }
  state.currentAction = action;
  send({ type: "action", action });
}

els.startResetButton.addEventListener("click", () => {
  configureSession();
  send({ type: "start_reset", seed: Number(els.seedInput.value) });
});

document.querySelector("#singleTrialButton").addEventListener("click", () => {
  state.mode = "test";
  configureSession();
  send({ type: "single_trial", seed: Number(els.seedInput.value) });
});

document.querySelector("#testPlanButton").addEventListener("click", () => {
  state.mode = "test";
  configureSession();
  send({ type: "test_plan" });
});

els.modeButtons.forEach((button) => {
  button.addEventListener("click", () => {
    state.mode = button.dataset.mode;
    configureSession();
  });
});

[els.trainTakeover, els.testEpisodes, els.seedInput].forEach((input) => {
  input.addEventListener("change", configureSession);
});

els.gameSpeed.addEventListener("input", () => {
  updateSpeedLabel();
  configureSession();
});

window.addEventListener("keydown", (event) => {
  if (event.repeat) {
    return;
  }
  window.clearTimeout(state.releaseTimer);
  if (event.key === "ArrowRight") {
    event.preventDefault();
    setAction(2);
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    setAction(3);
  } else if (event.key === " ") {
    event.preventDefault();
    setAction(1);
  }
});

window.addEventListener("keyup", (event) => {
  if (["ArrowRight", "ArrowLeft", " "].includes(event.key)) {
    event.preventDefault();
    window.clearTimeout(state.releaseTimer);
    state.releaseTimer = window.setTimeout(() => setAction(0), 120);
  }
});

ctx.fillStyle = "#020303";
ctx.fillRect(0, 0, els.canvas.width, els.canvas.height);
drawReturnChart([]);
updateSpeedLabel();
connect();
