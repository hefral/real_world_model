(function () {
  "use strict";

  const state = {
    ws: null,
    connected: false,
    arm: null,
    calibration: null,
    cameraOn: false,
    sliderValues: [90, 90, 90, 90, 90, 90],
    sliderTouched: [false, false, false, false, false, false],
    lastDragSendTs: [0, 0, 0, 0, 0, 0],
    cardsBuilt: false,
    viewer: null,
  };

  const els = {
    wsDot: document.getElementById("ws-dot"),
    hwInfo: document.getElementById("hw-info"),
    moveTime: document.getElementById("global-move-time"),
    softLimitToggle: document.getElementById("soft-limit-toggle"),
    liveDragToggle: document.getElementById("live-drag-toggle"),
    btnTorqueOn: document.getElementById("btn-torque-on"),
    btnTorqueOff: document.getElementById("btn-torque-off"),
    torqueBanner: document.getElementById("torque-banner"),
    torqueBannerText: document.getElementById("torque-banner-text"),
    jointsGrid: document.getElementById("joints-grid"),
    posesList: document.getElementById("poses-list"),
    savePoseForm: document.getElementById("save-pose-form"),
    poseName: document.getElementById("pose-name"),
    poseNote: document.getElementById("pose-note"),
    poseTime: document.getElementById("pose-time"),
    cameraImg: document.getElementById("camera-img"),
    cameraFpsHud: document.getElementById("camera-fps-hud"),
    cameraPlaceholder: document.getElementById("camera-placeholder"),
    btnCameraToggle: document.getElementById("btn-camera-toggle"),
    eventLog: document.getElementById("event-log"),
    urdfCanvas: document.getElementById("urdf-canvas"),
    fkHud: document.getElementById("fk-hud"),
    viewerStatus: document.getElementById("viewer-status"),
  };

  // Initialize 3D URDF Viewer on the left panel
  if (window.DofbotURDFViewer && els.urdfCanvas) {
    state.viewer = new window.DofbotURDFViewer(els.urdfCanvas, {
      urdfUrl: "/assets/urdf/dofbot.urdf",
      meshBaseUrl: "/assets/meshes",
      onStatus: (text) => {
        if (els.viewerStatus) els.viewerStatus.textContent = text;
      },
      onFK: (pos) => {
        if (els.fkHud) {
          els.fkHud.textContent =
            "末端 FK: X " + pos.x.toFixed(1) +
            " | Y " + pos.y.toFixed(1) +
            " | Z " + pos.z.toFixed(1) + " mm";
        }
      },
    });
  }

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (state.viewer) {
        state.viewer.setViewPreset(btn.getAttribute("data-view"));
      }
    });
  });

  function log(msg, level) {
    const line = document.createElement("div");
    line.className = "log-line " + (level || "");
    const t = new Date().toTimeString().slice(0, 8);
    line.textContent = "[" + t + "] " + msg;
    els.eventLog.appendChild(line);
    while (els.eventLog.children.length > 100) {
      els.eventLog.removeChild(els.eventLog.firstChild);
    }
    els.eventLog.scrollTop = els.eventLog.scrollHeight;
  }

  async function api(path, method, body) {
    const opts = {
      method: method || "GET",
      headers: { "Content-Type": "application/json" },
    };
    if (body !== undefined) {
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(path, opts);
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || ("HTTP " + resp.status));
    }
    return data;
  }

  function getMoveTime() {
    const v = parseInt(els.moveTime.value, 10);
    return isNaN(v) ? 800 : Math.max(100, Math.min(5000, v));
  }

  function pct(val, hwMin, hwMax) {
    const span = Math.max(1, hwMax - hwMin);
    const p = ((val - hwMin) / span) * 100;
    return Math.max(0, Math.min(100, p));
  }

  function sendJointMove(id, angle, timeMs) {
    const ms = timeMs || getMoveTime();
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify({
        cmd: "move_joint",
        id: id,
        angle: angle,
        time_ms: ms,
      }));
    } else {
      api("/api/joint", "POST", { id: id, angle: angle, time_ms: ms })
        .then((res) => {
          if (res.clamped) log("S" + id + " 超出软限位，已自动截断保护", "warn");
          applyArmState(res.state);
        })
        .catch((err) => log(err.message, "err"));
    }
  }

  function sendAllJoints(joints, timeMs) {
    const ms = timeMs || getMoveTime();
    api("/api/joints", "POST", { joints: joints, time_ms: ms })
      .then((res) => {
        log("同步下发 6 轴: [" + res.state.targets.join(", ") + "] (" + ms + "ms)" + (res.clamped ? " [已限位截断]" : ""), res.clamped ? "warn" : "ok");
        applyArmState(res.state);
      })
      .catch((err) => log(err.message, "err"));
  }

  function buildJointCards() {
    if (!state.calibration) return;
    els.jointsGrid.innerHTML = "";
    state.calibration.joints.forEach((j, idx) => {
      const isGripper = j.id === 6;
      const card = document.createElement("div");
      card.className = "joint-card" + (isGripper ? " gripper-card" : "");
      card.id = "joint-card-" + j.id;

      const gripperExtraButtons = isGripper
        ? `<button class="btn btn-xs btn-primary drive-btn" id="s6-open" title="移动到软限位 Min（张开）">张开</button>
           <button class="btn btn-xs drive-btn" id="s6-half" title="移动到软限位中值">半开</button>
           <button class="btn btn-xs btn-warn drive-btn" id="s6-close" title="移动到软限位 Max（闭合）">闭合</button>`
        : "";

      card.innerHTML = `
        <div class="joint-head">
          <div class="joint-title-wrap">
            <span class="servo-dot" id="s-dot-${j.id}"></span>
            <div>
              <div class="joint-name">${j.name}</div>
              <div class="joint-desc">${j.description} (硬件 ${j.hw_min}°~${j.hw_max}°)</div>
            </div>
          </div>
          <div class="joint-readout">
            <div class="actual-val" id="s-actual-${j.id}">--°</div>
            <div class="target-sub" id="s-target-${j.id}">目标 --°</div>
          </div>
        </div>

        <div class="range-viz" id="s-viz-${j.id}">
          <div class="range-soft-band" id="s-softband-${j.id}"></div>
          <div class="range-obs-band" id="s-obsband-${j.id}"></div>
          <div class="range-home-mark" id="s-homemark-${j.id}" title="Home 零位"></div>
          <div class="range-actual-needle" id="s-needle-${j.id}" title="当前实测角度"></div>
        </div>
        <div class="range-legend">
          <span id="s-leg-soft-${j.id}">软限位: ${j.soft_min}°~${j.soft_max}°</span>
          <span id="s-leg-obs-${j.id}">实测: --°~--°</span>
          <span id="s-leg-home-${j.id}">Home: ${j.home}°</span>
        </div>

        <div class="slider-row">
          <input type="range" id="s-range-${j.id}" min="${j.hw_min}" max="${j.hw_max}" step="0.1" value="${j.home}" />
          <input type="number" id="s-num-${j.id}" min="${j.hw_min}" max="${j.hw_max}" step="0.1" value="${j.home}" />
          <button class="btn btn-xs btn-primary drive-btn" id="s-go-${j.id}">下发</button>
        </div>

        <div class="step-row">
          <button class="btn btn-xs drive-btn" data-step="-10" data-id="${j.id}">-10°</button>
          <button class="btn btn-xs drive-btn" data-step="-5" data-id="${j.id}">-5°</button>
          <button class="btn btn-xs drive-btn" data-step="-1" data-id="${j.id}">-1°</button>
          <button class="btn btn-xs drive-btn" data-step="-0.5" data-id="${j.id}">-0.5°</button>
          <button class="btn btn-xs drive-btn" data-step="0.5" data-id="${j.id}">+0.5°</button>
          <button class="btn btn-xs drive-btn" data-step="1" data-id="${j.id}">+1°</button>
          <button class="btn btn-xs drive-btn" data-step="5" data-id="${j.id}">+5°</button>
          <button class="btn btn-xs drive-btn" data-step="10" data-id="${j.id}">+10°</button>
          <span class="step-spacer"></span>
          ${gripperExtraButtons}
          <button class="btn btn-xs drive-btn" id="s-gohome-${j.id}">回 Home</button>
        </div>

        <div class="cal-box">
          <div class="cal-row">
            <label>Min <input type="number" id="cal-min-${j.id}" value="${j.soft_min}" min="${j.hw_min}" max="${j.hw_max}" step="0.1" /></label>
            <label>Max <input type="number" id="cal-max-${j.id}" value="${j.soft_max}" min="${j.hw_min}" max="${j.hw_max}" step="0.1" /></label>
            <label>Home <input type="number" id="cal-home-${j.id}" value="${j.home}" min="${j.hw_min}" max="${j.hw_max}" step="0.1" /></label>
            <button class="btn btn-xs btn-accent" id="cal-save-${j.id}">保存</button>
          </div>
          <div class="cal-row">
            <button class="btn btn-xs" id="cal-cur-min-${j.id}">当前→Min</button>
            <button class="btn btn-xs" id="cal-cur-max-${j.id}">当前→Max</button>
            <button class="btn btn-xs" id="cal-cur-home-${j.id}">当前→Home</button>
            <button class="btn btn-xs" id="cal-use-obs-${j.id}">套用实测范围</button>
          </div>
          <input class="cal-note" type="text" id="cal-note-${j.id}" value="${(j.zero_note || "").replace(/"/g, "&quot;")}" placeholder="零点/方向备注（修改后点保存）" />
        </div>
      `;
      els.jointsGrid.appendChild(card);

      const rangeEl = document.getElementById("s-range-" + j.id);
      const numEl = document.getElementById("s-num-" + j.id);

      rangeEl.addEventListener("input", () => {
        const val = parseFloat(rangeEl.value);
        state.sliderValues[idx] = val;
        state.sliderTouched[idx] = true;
        numEl.value = val;
        if (els.liveDragToggle.checked) {
          const now = Date.now();
          if (now - state.lastDragSendTs[idx] >= 90) {
            state.lastDragSendTs[idx] = now;
            sendJointMove(j.id, val, Math.min(getMoveTime(), 250));
          }
        }
      });

      rangeEl.addEventListener("change", () => {
        const val = parseFloat(rangeEl.value);
        state.sliderValues[idx] = val;
        state.sliderTouched[idx] = true;
        numEl.value = val;
        sendJointMove(j.id, val, getMoveTime());
      });

      document.getElementById("s-go-" + j.id).addEventListener("click", () => {
        const val = parseFloat(numEl.value);
        if (isNaN(val)) return;
        state.sliderValues[idx] = val;
        rangeEl.value = val;
        sendJointMove(j.id, val, getMoveTime());
      });

      numEl.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter") {
          document.getElementById("s-go-" + j.id).click();
        }
      });

      card.querySelectorAll("[data-step]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const delta = parseFloat(btn.getAttribute("data-step"));
          const base = state.arm && state.arm.targets ? state.arm.targets[idx] : state.sliderValues[idx];
          const next = Math.round((base + delta) * 100) / 100;
          state.sliderValues[idx] = next;
          rangeEl.value = next;
          numEl.value = next;
          sendJointMove(j.id, next, Math.min(getMoveTime(), 400));
        });
      });

      document.getElementById("s-gohome-" + j.id).addEventListener("click", () => {
        const spec = state.calibration.joints[idx];
        state.sliderValues[idx] = spec.home;
        rangeEl.value = spec.home;
        numEl.value = spec.home;
        sendJointMove(j.id, spec.home, getMoveTime());
      });

      if (isGripper) {
        const moveGripper = (target) => {
          state.sliderValues[5] = target;
          rangeEl.value = target;
          numEl.value = target;
          sendJointMove(6, target, Math.min(getMoveTime(), 500));
        };
        document.getElementById("s6-open").addEventListener("click", () => {
          moveGripper(state.calibration.joints[5].soft_min);
        });
        document.getElementById("s6-half").addEventListener("click", () => {
          const sp = state.calibration.joints[5];
          moveGripper(Math.round((sp.soft_min + sp.soft_max) / 2));
        });
        document.getElementById("s6-close").addEventListener("click", () => {
          moveGripper(state.calibration.joints[5].soft_max);
        });
      }

      // Calibration buttons
      function saveJointCal(payload, desc) {
        api("/api/calibration/joint", "POST", Object.assign({ id: j.id }, payload))
          .then((res) => {
            applyCalibration(res.calibration);
            log("S" + j.id + " 标定已保存: " + desc, "ok");
          })
          .catch((err) => log("标定保存失败: " + err.message, "err"));
      }

      document.getElementById("cal-save-" + j.id).addEventListener("click", () => {
        saveJointCal({
          soft_min: parseFloat(document.getElementById("cal-min-" + j.id).value),
          soft_max: parseFloat(document.getElementById("cal-max-" + j.id).value),
          home: parseFloat(document.getElementById("cal-home-" + j.id).value),
          zero_note: document.getElementById("cal-note-" + j.id).value,
        }, "手动修改参数");
      });

      document.getElementById("cal-cur-min-" + j.id).addEventListener("click", () => {
        const cur = state.arm && state.arm.angles[idx];
        if (cur === null || cur === undefined) return log("当前角度无效", "err");
        saveJointCal({ soft_min: cur }, "soft_min = " + cur + "°");
      });

      document.getElementById("cal-cur-max-" + j.id).addEventListener("click", () => {
        const cur = state.arm && state.arm.angles[idx];
        if (cur === null || cur === undefined) return log("当前角度无效", "err");
        saveJointCal({ soft_max: cur }, "soft_max = " + cur + "°");
      });

      document.getElementById("cal-cur-home-" + j.id).addEventListener("click", () => {
        const cur = state.arm && state.arm.angles[idx];
        if (cur === null || cur === undefined) return log("当前角度无效", "err");
        saveJointCal({ home: cur }, "home = " + cur + "°");
      });

      document.getElementById("cal-use-obs-" + j.id).addEventListener("click", () => {
        const oMin = state.arm && state.arm.observed_min[idx];
        const oMax = state.arm && state.arm.observed_max[idx];
        if (oMin === null || oMax === null || oMin === undefined || oMax === undefined) {
          return log("暂无实测范围数据", "err");
        }
        saveJointCal({ soft_min: oMin, soft_max: oMax }, "套用实测 [" + oMin + "° ~ " + oMax + "°]");
      });
    });

    state.cardsBuilt = true;
  }

  function applyCalibration(cfg) {
    state.calibration = cfg;
    if (!state.cardsBuilt) {
      buildJointCards();
    }
    els.softLimitToggle.checked = !!cfg.enforce_soft_limits;
    if (document.activeElement !== els.moveTime) {
      els.moveTime.value = cfg.default_move_time_ms || 800;
    }

    cfg.joints.forEach((j) => {
      const rangeEl = document.getElementById("s-range-" + j.id);
      const numEl = document.getElementById("s-num-" + j.id);
      const minBound = cfg.enforce_soft_limits ? j.soft_min : j.hw_min;
      const maxBound = cfg.enforce_soft_limits ? j.soft_max : j.hw_max;
      rangeEl.min = minBound;
      rangeEl.max = maxBound;
      numEl.min = minBound;
      numEl.max = maxBound;

      const softBand = document.getElementById("s-softband-" + j.id);
      const leftPct = pct(j.soft_min, j.hw_min, j.hw_max);
      const rightPct = pct(j.soft_max, j.hw_min, j.hw_max);
      softBand.style.left = leftPct + "%";
      softBand.style.width = Math.max(0.5, rightPct - leftPct) + "%";

      const homeMark = document.getElementById("s-homemark-" + j.id);
      homeMark.style.left = pct(j.home, j.hw_min, j.hw_max) + "%";

      document.getElementById("s-leg-soft-" + j.id).textContent = "软限位: " + j.soft_min + "°~" + j.soft_max + "°";
      document.getElementById("s-leg-home-" + j.id).textContent = "Home: " + j.home + "°";

      const minIn = document.getElementById("cal-min-" + j.id);
      const maxIn = document.getElementById("cal-max-" + j.id);
      const homeIn = document.getElementById("cal-home-" + j.id);
      const noteIn = document.getElementById("cal-note-" + j.id);
      if (document.activeElement !== minIn) minIn.value = j.soft_min;
      if (document.activeElement !== maxIn) maxIn.value = j.soft_max;
      if (document.activeElement !== homeIn) homeIn.value = j.home;
      if (document.activeElement !== noteIn) noteIn.value = j.zero_note || "";
    });

    renderPoses(cfg.poses || []);
  }

  function renderPoses(poses) {
    els.posesList.innerHTML = "";
    if (!poses.length) {
      els.posesList.innerHTML = '<div class="pose-note">暂无保存的点位</div>';
      return;
    }
    poses.forEach((p) => {
      const div = document.createElement("div");
      div.className = "pose-item";
      div.innerHTML = `
        <div class="pose-item-top">
          <span class="pose-name">${p.name}</span>
          <div style="display:flex;gap:4px;">
            <button class="btn btn-xs btn-primary drive-btn" data-go-pose="${p.id}">执行 (${p.move_time_ms}ms)</button>
            <button class="btn btn-xs" data-del-pose="${p.id}">删除</button>
          </div>
        </div>
        <div class="pose-angles">[${p.joints.join(", ")}]</div>
        ${p.note ? `<div class="pose-note">${p.note}</div>` : ""}
      `;
      els.posesList.appendChild(div);
    });

    els.posesList.querySelectorAll("[data-go-pose]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-go-pose");
        api("/api/poses/" + encodeURIComponent(pid) + "/go", "POST", {})
          .then((res) => {
            log("执行点位「" + res.pose.name + "」" + (res.clamped ? " [已限位截断]" : ""), res.clamped ? "warn" : "ok");
            applyArmState(res.state);
          })
          .catch((err) => log(err.message, "err"));
      });
    });

    els.posesList.querySelectorAll("[data-del-pose]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pid = btn.getAttribute("data-del-pose");
        api("/api/poses/" + encodeURIComponent(pid), "DELETE")
          .then((res) => {
            applyCalibration(res.calibration);
            log("已删除点位", "ok");
          })
          .catch((err) => log(err.message, "err"));
      });
    });

    updateDriveDisabledState();
  }

  function updateDriveDisabledState() {
    const isFreeDrag = state.arm && state.arm.torque_enabled === false;
    document.querySelectorAll(".drive-btn").forEach((el) => {
      el.disabled = !!isFreeDrag;
    });
    for (let i = 1; i <= 6; i++) {
      const r = document.getElementById("s-range-" + i);
      if (r) r.disabled = !!isFreeDrag;
    }
  }

  function applyArmState(arm) {
    state.arm = arm;
    if (state.viewer && arm.angles) {
      state.viewer.setAngles(arm.angles);
    }
    if (!state.calibration) return;

    const onlineCount = (arm.servos_online || []).filter(Boolean).length;
    els.hwInfo.textContent =
      (arm.mode === "hardware" ? "DOFBOT 硬件" : "MOCK 模拟") +
      " v" + (arm.hardversion || "?") +
      " | 在线舵机: " + onlineCount + "/6" +
      (arm.read_errors ? " | I2C重试: " + arm.read_errors : "");

    els.torqueBanner.classList.remove("free-drag", "locked");
    if (arm.torque_enabled === false) {
      els.torqueBanner.classList.add("free-drag");
      els.torqueBannerText.textContent = "🔓 当前模式：已卸力（自由拖动示教）— 电机驱动已安全锁定，可手动掰动机械臂测零点与行程";
    } else if (arm.torque_enabled === true) {
      els.torqueBanner.classList.add("locked");
      els.torqueBannerText.textContent = "🔒 当前模式：扭矩已开启（电机控制激活）— 拖动或点击步进即可单独调节关节与夹爪";
    } else {
      els.torqueBannerText.textContent = "● 初始只读监控状态 — 可直接点「紧急卸力」手动探索行程，或单独调节各关节/夹爪";
    }

    state.calibration.joints.forEach((j, idx) => {
      const actual = arm.angles[idx];
      const rawPos = arm.raw_pos ? arm.raw_pos[idx] : null;
      const target = arm.targets[idx];
      const online = arm.servos_online[idx];
      const obsMin = arm.observed_min[idx];
      const obsMax = arm.observed_max[idx];

      const dot = document.getElementById("s-dot-" + j.id);
      dot.className = "servo-dot " + (online ? "ok" : "err");
      dot.title = online ? "在线 (0xda)" : "离线或未响应";

      document.getElementById("s-actual-" + j.id).textContent =
        actual !== null && actual !== undefined ? Number(actual).toFixed(2) + "°" : "--°";
      const targetStr = target !== null && target !== undefined ? Number(target).toFixed(2) + "°" : "--°";
      const rawStr = rawPos !== null && rawPos !== undefined ? (" | raw " + rawPos) : "";
      document.getElementById("s-target-" + j.id).textContent = "目标 " + targetStr + rawStr;

      const needle = document.getElementById("s-needle-" + j.id);
      if (actual !== null && actual !== undefined) {
        needle.style.display = "block";
        needle.style.left = pct(actual, j.hw_min, j.hw_max) + "%";
      } else {
        needle.style.display = "none";
      }

      const obsBand = document.getElementById("s-obsband-" + j.id);
      if (obsMin !== null && obsMax !== null && obsMin !== undefined && obsMax !== undefined) {
        const l = pct(obsMin, j.hw_min, j.hw_max);
        const r = pct(obsMax, j.hw_min, j.hw_max);
        obsBand.style.display = "block";
        obsBand.style.left = l + "%";
        obsBand.style.width = Math.max(0.8, r - l) + "%";
        document.getElementById("s-leg-obs-" + j.id).textContent =
          "实测: " + Number(obsMin).toFixed(2) + "°~" + Number(obsMax).toFixed(2) + "°";
      } else {
        obsBand.style.display = "none";
        document.getElementById("s-leg-obs-" + j.id).textContent = "实测: --°~--°";
      }

      const rangeEl = document.getElementById("s-range-" + j.id);
      const numEl = document.getElementById("s-num-" + j.id);
      if (
        (arm.torque_enabled === false || !state.sliderTouched[idx]) &&
        actual !== null &&
        actual !== undefined &&
        document.activeElement !== rangeEl &&
        document.activeElement !== numEl
      ) {
        state.sliderValues[idx] = actual;
        rangeEl.value = actual;
        numEl.value = actual;
      }
    });

    updateDriveDisabledState();
  }

  function applyCameraStatus(cam) {
    if (!cam || !els.cameraFpsHud) return;
    if (state.cameraOn) {
      els.cameraFpsHud.style.display = "block";
      if (cam.last_error) {
        els.cameraFpsHud.textContent = "摄像头错误: " + cam.last_error;
      } else {
        const res = (cam.width && cam.height) ? (cam.width + "×" + cam.height + " | ") : "";
        els.cameraFpsHud.textContent =
          res +
          "采集 " + Number(cam.capture_fps || 0).toFixed(1) + " FPS" +
          " | 推流 " + Number(cam.stream_fps || 0).toFixed(1) + " FPS";
      }
    } else {
      els.cameraFpsHud.style.display = "none";
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(proto + "//" + location.host + "/ws");
    state.ws = ws;

    ws.onopen = () => {
      state.connected = true;
      els.wsDot.className = "brand-dot online";
      log("WebSocket 已连接", "ok");
    };

    ws.onclose = () => {
      state.connected = false;
      els.wsDot.className = "brand-dot offline";
      log("连接断开，2 秒后自动重连...", "warn");
      setTimeout(connectWS, 2000);
    };

    ws.onerror = () => {
      ws.close();
    };

    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "init") {
        applyCalibration(msg.calibration);
        applyArmState(msg.state);
        applyCameraStatus(msg.camera);
      } else if (msg.type === "state") {
        applyArmState(msg.state);
        if (msg.camera) applyCameraStatus(msg.camera);
      } else if (msg.type === "calibration") {
        applyCalibration(msg.calibration);
      } else if (msg.type === "ack") {
        if (msg.clamped) {
          log("目标角度超出软限位，已自动截断保护", "warn");
        }
        if (msg.state) applyArmState(msg.state);
      } else if (msg.type === "error") {
        log(msg.error, "err");
      }
    };
  }

  document.querySelectorAll("[data-movetime]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ms = parseInt(btn.getAttribute("data-movetime"), 10);
      els.moveTime.value = ms;
      api("/api/calibration/settings", "POST", { default_move_time_ms: ms }).catch(() => {});
    });
  });

  els.moveTime.addEventListener("change", () => {
    api("/api/calibration/settings", "POST", { default_move_time_ms: getMoveTime() }).catch(() => {});
  });

  els.softLimitToggle.addEventListener("change", () => {
    const enabled = els.softLimitToggle.checked;
    api("/api/calibration/settings", "POST", { enforce_soft_limits: enabled })
      .then((res) => {
        applyCalibration(res.calibration);
        log(enabled ? "已开启安全软限位保护" : "警告：已关闭软限位保护（仅保留硬件极限保护）", enabled ? "ok" : "warn");
      })
      .catch((err) => log(err.message, "err"));
  });

  els.btnTorqueOn.addEventListener("click", () => {
    api("/api/torque", "POST", { enabled: true })
      .then((res) => {
        state.sliderTouched = [false, false, false, false, false, false];
        applyArmState(res.state);
        log("已开启扭矩并锁定当前物理姿态（无跳变）", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  els.btnTorqueOff.addEventListener("click", () => {
    api("/api/torque", "POST", { enabled: false })
      .then((res) => {
        state.sliderTouched = [false, false, false, false, false, false];
        applyArmState(res.state);
        log("已释放全部 6 轴扭矩（自由拖动模式）", "warn");
      })
      .catch((err) => log(err.message, "err"));
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      els.btnTorqueOff.click();
    }
  });

  document.getElementById("btn-sync-targets").addEventListener("click", () => {
    api("/api/sync_targets", "POST")
      .then((res) => {
        state.sliderTouched = [false, false, false, false, false, false];
        applyArmState(res.state);
        log("已将实测角度同步至所有滑块", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  document.getElementById("btn-reset-observed").addEventListener("click", () => {
    api("/api/observed/reset", "POST")
      .then((res) => {
        applyArmState(res.state);
        log("已清零实测极值记录", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  document.getElementById("btn-send-all").addEventListener("click", () => {
    const joints = [];
    for (let i = 1; i <= 6; i++) {
      joints.push(parseFloat(document.getElementById("s-num-" + i).value));
    }
    sendAllJoints(joints, getMoveTime());
  });

  document.getElementById("btn-go-home").addEventListener("click", () => {
    api("/api/home/go", "POST", { time_ms: Math.max(1000, getMoveTime()) })
      .then((res) => {
        state.sliderTouched = [false, false, false, false, false, false];
        applyArmState(res.state);
        log("正在返回标定 Home 零位...", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  document.getElementById("btn-set-home-all").addEventListener("click", () => {
    api("/api/calibration/set_home_current", "POST")
      .then((res) => {
        applyCalibration(res.calibration);
        log("已将当前 6 轴实测角度全部设为 Home 零位", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  els.savePoseForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const name = els.poseName.value.trim();
    if (!name) return;
    api("/api/poses", "POST", {
      name: name,
      note: els.poseNote.value.trim(),
      move_time_ms: parseInt(els.poseTime.value, 10) || 1000,
    })
      .then((res) => {
        applyCalibration(res.calibration);
        els.poseName.value = "";
        els.poseNote.value = "";
        log("已保存当前姿态为点位「" + name + "」", "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  els.btnCameraToggle.addEventListener("click", () => {
    state.cameraOn = !state.cameraOn;
    if (state.cameraOn) {
      els.cameraImg.src = "/api/camera/stream?t=" + Date.now();
      els.cameraImg.style.display = "block";
      els.cameraFpsHud.style.display = "block";
      els.cameraFpsHud.textContent = "正在启动摄像头...";
      els.cameraPlaceholder.style.display = "none";
      els.btnCameraToggle.textContent = "关闭画面";
      els.btnCameraToggle.classList.remove("btn-primary");
      log("已开启实时摄像头流", "ok");
    } else {
      els.cameraImg.src = "";
      els.cameraImg.style.display = "none";
      els.cameraFpsHud.style.display = "none";
      els.cameraPlaceholder.style.display = "block";
      els.btnCameraToggle.textContent = "开启画面";
      els.btnCameraToggle.classList.add("btn-primary");
      log("已关闭实时摄像头流");
    }
  });

  document.getElementById("btn-ping").addEventListener("click", () => {
    api("/api/ping", "POST")
      .then((res) => {
        applyArmState(res.state);
        log("Ping 结果: " + JSON.stringify(res.pings), "ok");
      })
      .catch((err) => log(err.message, "err"));
  });

  document.getElementById("btn-beep").addEventListener("click", () => {
    api("/api/buzzer", "POST", { delay: 2 })
      .then(() => log("蜂鸣器已触发", "ok"))
      .catch((err) => log(err.message, "err"));
  });

  document.getElementById("btn-export-cal").addEventListener("click", () => {
    if (!state.calibration) return;
    const blob = new Blob([JSON.stringify(state.calibration, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "dofbot_calibration.json";
    a.click();
    URL.revokeObjectURL(url);
    log("已导出标定 JSON 文件", "ok");
  });

  document.getElementById("btn-reset-cal").addEventListener("click", () => {
    if (!confirm("确认恢复默认软限位与默认点位？当前自定义标定将被覆盖。")) return;
    api("/api/calibration/reset", "POST")
      .then((res) => {
        applyCalibration(res.calibration);
        log("已恢复默认标定配置", "warn");
      })
      .catch((err) => log(err.message, "err"));
  });

  connectWS();
})();
