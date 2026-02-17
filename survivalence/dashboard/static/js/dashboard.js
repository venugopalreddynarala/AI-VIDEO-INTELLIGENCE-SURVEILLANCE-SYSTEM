/* ============================================================
   Survivalence – Real-Time CCTV Dashboard
   Supports REAL camera feeds (RTSP, webcam, cloud) + simulation
   ============================================================ */

(function () {
    "use strict";

    const API   = window.location.origin;
    const WS    = API.replace(/^http/, "ws");
    const POLL  = 5000;
    const TOAST = 6000;
    const SIM_W = 640, SIM_H = 360;

    /* ── palette ─────────────────────────────────────── */
    const COLORS = [
        [52,211,153],[78,140,255],[251,191,36],
        [167,139,250],[248,113,113],[96,165,250],
        [52,211,153],[234,179,8],[244,114,182],
    ];

    /* ── state ───────────────────────────────────────── */
    const S = {
        cameras: [], alerts: [], metrics: {},
        wsAlerts: null,
        wsStreams: {},       // cam_id -> WS for detection tracks
        wsVideo: {},         // cam_id -> WS for JPEG frames
        serverData: {},      // cam_id -> latest detection tracks
        videoFrames: {},     // cam_id -> Image (last decoded JPEG)
        videoConnected: {},  // cam_id -> bool (real feed active)
        localSims: {},       // cam_id -> { tracks, nextId, cfg }
        canvases: {},        // cam_id -> { canvas, cam }
        anim: false,
        charts: {}, pollTimer: null, connected: false,
        alertFilter: { camera: "all", lobby: "all", severity: "all" },
        lobbies: [],
        alarmMuted: false,
        alarmActive: false,
    };

    const $ = (q, c) => (c || document).querySelector(q);

    /* ── helpers ─────────────────────────────────────── */
    function relTime(iso) {
        const s = Math.floor((Date.now() - new Date(iso)) / 1000);
        if (s < 60) return s + "s ago";
        if (s < 3600) return (s / 60 | 0) + "m ago";
        if (s < 86400) return (s / 3600 | 0) + "h ago";
        return (s / 86400 | 0) + "d ago";
    }
    const pct = v => (v * 100).toFixed(1) + "%";
    const sevClass = s => "severity-" + (s || "low").toLowerCase();

    async function api(path, opts) {
        try {
            const r = await fetch(API + path, opts);
            if (!r.ok) throw 0;
            return await r.json();
        } catch { return null; }
    }

    /* ── toasts ──────────────────────────────────────── */
    function toast(title, body, sev) {
        let c = $(".toast-container");
        if (!c) { c = document.createElement("div"); c.className = "toast-container"; document.body.appendChild(c); }
        const e = document.createElement("div");
        e.className = "toast " + sevClass(sev);
        e.innerHTML = '<div class="toast-title">' + title + '</div><div class="toast-body">' + body + '</div>';
        c.appendChild(e);
        setTimeout(() => { e.classList.add("removing"); e.onanimationend = () => e.remove(); }, TOAST);
    }

    /* ── alarm audio system ──────────────────────────── */
    let alarmAudioCtx = null;
    function playAlarmSound(level) {
        if (S.alarmMuted) return;
        try {
            if (!alarmAudioCtx) alarmAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = alarmAudioCtx.createOscillator();
            const gain = alarmAudioCtx.createGain();
            osc.connect(gain);
            gain.connect(alarmAudioCtx.destination);
            if (level === "critical") {
                osc.type = "square"; osc.frequency.value = 880;
                gain.gain.value = 0.15;
                osc.start(); osc.stop(alarmAudioCtx.currentTime + 0.5);
                setTimeout(() => {
                    try {
                        const o2 = alarmAudioCtx.createOscillator();
                        const g2 = alarmAudioCtx.createGain();
                        o2.connect(g2); g2.connect(alarmAudioCtx.destination);
                        o2.type = "square"; o2.frequency.value = 1100; g2.gain.value = 0.15;
                        o2.start(); o2.stop(alarmAudioCtx.currentTime + 0.5);
                    } catch {}
                }, 600);
            } else {
                osc.type = "sine"; osc.frequency.value = 660;
                gain.gain.value = 0.1;
                osc.start(); osc.stop(alarmAudioCtx.currentTime + 0.3);
            }
        } catch {}
    }

    function showAlarmBanner(alert) {
        const banner = document.getElementById("alarm-banner");
        if (!banner) return;
        const txt = document.getElementById("alarm-text");
        if (txt) {
            const eName = (alert.event_type || "Event").replace(/_/g, " ").toUpperCase();
            txt.textContent = "ALARM: " + eName + " — " + (alert.camera_id || "Unknown") + " — " + pct(alert.probability || 0);
        }
        banner.style.display = "flex";
        banner.className = "alarm-banner alarm-" + (alert.severity || "high");
        S.alarmActive = true;
        if (alert.alarm_sound) playAlarmSound(alert.severity);
    }

    window.dismissAlarm = function() {
        const banner = document.getElementById("alarm-banner");
        if (banner) banner.style.display = "none";
        S.alarmActive = false;
    };

    /* ── alert filtering ─────────────────────────────── */
    function matchesAlertFilter(alert) {
        const f = S.alertFilter;
        if (f.camera !== "all" && alert.camera_id !== f.camera) return false;
        if (f.severity !== "all" && alert.severity !== f.severity) return false;
        if (f.lobby !== "all") {
            const lobby = S.lobbies.find(l => l.lobby_id === f.lobby);
            if (lobby && !lobby.camera_ids.includes(alert.camera_id)) return false;
        }
        return true;
    }

    function applyAlertFilter() {
        renderAlerts();
    }

    /* ═══════════════════════════════════════════════════
       CLIENT-SIDE TRACK SIMULATION (fallback when no server data)
       ═══════════════════════════════════════════════════ */

    const TRACK_CONFIGS = {
        "cam-lobby-01":     { n: 6,  speed: 1.0 },
        "cam-parking-02":   { n: 3,  speed: 0.7 },
        "cam-entrance-03":  { n: 10, speed: 1.3 },
        "cam-corridor-04":  { n: 4,  speed: 0.9 },
        "cam-warehouse-06": { n: 2,  speed: 0.5 },
    };

    function makeTrack(id) {
        const edge = Math.random() * 4 | 0;
        const w = 22 + Math.random() * 16;
        const h = w * (1.8 + Math.random() * 0.6);
        let x, y, vx, vy;
        const spd = 0.8 + Math.random() * 1.5;
        if (edge === 0) { x = -w; y = Math.random() * SIM_H; vx = spd; vy = (Math.random() - 0.5) * 0.6; }
        else if (edge === 1) { x = SIM_W; y = Math.random() * SIM_H; vx = -spd; vy = (Math.random() - 0.5) * 0.6; }
        else if (edge === 2) { x = Math.random() * SIM_W; y = -h; vx = (Math.random() - 0.5) * 0.6; vy = spd; }
        else { x = Math.random() * SIM_W; y = SIM_H; vx = (Math.random() - 0.5) * 0.6; vy = -spd; }
        return { track_id: id, x, y, w, h, vx, vy, color_idx: id % COLORS.length, "class": "person", age: 0 };
    }

    function initLocalSim(camId) {
        const cfg = TRACK_CONFIGS[camId] || { n: 4, speed: 1 };
        const tracks = [];
        let nextId = 100;
        for (let i = 0; i < cfg.n; i++) tracks.push(makeTrack(nextId++));
        S.localSims[camId] = { tracks, nextId, cfg };
    }

    function tickLocalSim(camId, dt) {
        const sim = S.localSims[camId];
        if (!sim) return [];
        const spd = sim.cfg.speed;
        const margin = 60;
        sim.tracks = sim.tracks.filter(t => {
            t.x += t.vx * spd * dt * 60;
            t.y += t.vy * spd * dt * 60;
            t.vx += (Math.random() - 0.5) * 0.02;
            t.vy += (Math.random() - 0.5) * 0.02;
            t.age += dt;
            return !(t.x < -margin || t.x > SIM_W + margin || t.y < -margin || t.y > SIM_H + margin);
        });
        while (sim.tracks.length < sim.cfg.n) sim.tracks.push(makeTrack(sim.nextId++));
        return sim.tracks;
    }

    /* ═══════════════════════════════════════════════════
       REAL VIDEO FEED — WebSocket JPEG frames
       ═══════════════════════════════════════════════════ */

    function connectVideoFeed(camId) {
        if (S.wsVideo[camId]) return;
        try {
            const ws = new WebSocket(WS + "/ws/video/" + camId);
            ws.onopen = () => {
                S.videoConnected[camId] = true;
                console.log("[VIDEO] connected:", camId);
                // Update badge
                const tile = document.querySelector('[data-camera="' + camId + '"]');
                if (tile) {
                    const badge = tile.querySelector(".source-badge");
                    if (badge) { badge.textContent = "LIVE FEED"; badge.className = "source-badge live"; }
                }
            };
            ws.onmessage = e => {
                // Received base64 JPEG — decode into an Image
                const img = new Image();
                img.onload = () => { S.videoFrames[camId] = img; };
                img.src = "data:image/jpeg;base64," + e.data;
            };
            ws.onclose = () => {
                delete S.wsVideo[camId];
                S.videoConnected[camId] = false;
                console.log("[VIDEO] disconnected:", camId);
                setTimeout(() => connectVideoFeed(camId), 3000);
            };
            ws.onerror = () => ws.close();
            S.wsVideo[camId] = ws;
        } catch { }
    }

    /* ═══════════════════════════════════════════════════
       CANVAS RENDERING
       Renders real video frame (if available) or simulated background
       Then overlays AI detection bounding boxes
       ═══════════════════════════════════════════════════ */

    function sizeCanvas(canvas) {
        // Fullscreen canvas is sized by drawFullscreenFrame — just read its current size
        if (canvas.id === "cv-fullscreen") {
            const dpr = window.devicePixelRatio || 1;
            const w = Math.round(canvas.width / dpr) || 640;
            const h = Math.round(canvas.height / dpr) || 360;
            return { w, h, dpr };
        }
        const par = canvas.parentElement;
        if (!par) return { w: 640, h: 360 };
        const w = par.clientWidth || 640;
        const h = Math.round(w * 9 / 16);
        const dpr = window.devicePixelRatio || 1;
        const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
        if (canvas.width !== bw || canvas.height !== bh) {
            canvas.width = bw; canvas.height = bh;
        }
        return { w, h, dpr };
    }

    function drawFrame(camId, canvas, cam, now, dt) {
        const { w, h, dpr } = sizeCanvas(canvas);
        if (w < 10) return;
        const ctx = canvas.getContext("2d");

        ctx.save();
        ctx.scale(dpr, dpr);

        const isActive = cam.status === "active";
        const sx = w / SIM_W, sy = h / SIM_H;
        const hasRealVideo = !!S.videoFrames[camId];
        const t = now * 0.001;

        // ──────────── BACKGROUND ────────────
        if (hasRealVideo) {
            // REAL VIDEO FRAME — draw the actual camera image
            const img = S.videoFrames[camId];
            ctx.drawImage(img, 0, 0, w, h);
            // Slight darkening for overlay readability
            ctx.fillStyle = "rgba(0,0,0,0.05)";
            ctx.fillRect(0, 0, w, h);
        } else {
            // SIMULATED — dark surveillance background
            ctx.fillStyle = "#080a12";
            ctx.fillRect(0, 0, w, h);
            ctx.fillStyle = "rgba(15,17,28," + (0.35 + 0.06 * Math.sin(t * 2.5)) + ")";
            ctx.fillRect(0, 0, w, h);

            // noise speckles
            ctx.fillStyle = "rgba(255,255,255,0.008)";
            for (let i = 0; i < 60; i++) {
                ctx.fillRect(Math.random() * w, Math.random() * h, 1, 1);
            }

            // scan lines
            ctx.strokeStyle = "rgba(255,255,255,0.015)";
            ctx.lineWidth = 0.5;
            for (let y = 0; y < h; y += 3) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

            // grid
            ctx.strokeStyle = "rgba(78,140,255,0.04)";
            for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
            for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }

            // perspective lines
            ctx.strokeStyle = "rgba(78,140,255,0.02)";
            ctx.lineWidth = 0.5;
            const vanishX = w / 2, vanishY = h * 0.2;
            for (let i = 0; i < 6; i++) {
                ctx.beginPath(); ctx.moveTo((i / 5) * w, h); ctx.lineTo(vanishX, vanishY); ctx.stroke();
            }
        }

        if (!isActive) {
            ctx.fillStyle = "rgba(248,113,113,0.3)";
            ctx.font = Math.round(h * 0.12) + "px sans-serif";
            ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText("\u23F8", w / 2, h / 2 - 10);
            ctx.fillStyle = "rgba(248,113,113,0.6)";
            ctx.font = "12px sans-serif";
            ctx.fillText("CAMERA OFFLINE", w / 2, h / 2 + 18);
            stampTime(ctx, w, h, now);
            ctx.restore(); return;
        }

        // ──────────── DETECTION TRACKS ────────────
        // When real video is active, the server draws AI detections
        // on the JPEG via YOLOv8 — no client-side boxes needed.
        // Client-side sim only runs for cameras WITHOUT real video.
        const sd = S.serverData[camId];
        let tracks = [];
        if (hasRealVideo) {
            // Server handles drawing. We just use data for HUD counters.
            tracks = sd?.tracks || [];
        } else if (sd && sd.tracks && sd.tracks.length > 0) {
            tracks = sd.tracks;
        } else {
            tracks = tickLocalSim(camId, dt);
        }
        const nTracks = tracks.length;

        // Draw detection boxes ONLY for simulated cameras (no real video)
        // Real cameras: bounding boxes are drawn server-side by YOLOv8
        if (!hasRealVideo) {
            for (const tk of tracks) {
                const tx = tk.x * sx, ty = tk.y * sy;
                const tw = tk.w * sx, th = tk.h * sy;
                const rgb = COLORS[tk.color_idx % COLORS.length];
                const pulse = 0.55 + 0.3 * Math.sin(now * 0.003 + tk.track_id);

                // glow
                ctx.fillStyle = "rgba(" + rgb + ",0.08)";
                ctx.fillRect(tx - 3, ty - 3, tw + 6, th + 6);

                // silhouette
                ctx.fillStyle = "rgba(" + rgb + ",0.12)";
                ctx.beginPath(); ctx.arc(tx + tw / 2, ty + tw * 0.35, tw * 0.3, 0, Math.PI * 2); ctx.fill();
                ctx.strokeStyle = "rgba(" + rgb + ",0.1)";
                ctx.lineWidth = tw * 0.25;
                ctx.beginPath(); ctx.moveTo(tx + tw / 2, ty + tw * 0.5); ctx.lineTo(tx + tw / 2, ty + th * 0.8); ctx.stroke();

                // bounding box
                ctx.strokeStyle = "rgba(" + rgb + "," + pulse.toFixed(2) + ")";
                ctx.lineWidth = 1.5;
                ctx.strokeRect(tx, ty, tw, th);

                // corner accents
                const cl = Math.min(10, tw * 0.3);
                ctx.lineWidth = 2.5;
                ctx.strokeStyle = "rgba(" + rgb + ",0.95)";
                ctx.beginPath(); ctx.moveTo(tx, ty + cl); ctx.lineTo(tx, ty); ctx.lineTo(tx + cl, ty); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(tx + tw - cl, ty); ctx.lineTo(tx + tw, ty); ctx.lineTo(tx + tw, ty + cl); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(tx, ty + th - cl); ctx.lineTo(tx, ty + th); ctx.lineTo(tx + cl, ty + th); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(tx + tw - cl, ty + th); ctx.lineTo(tx + tw, ty + th); ctx.lineTo(tx + tw, ty + th - cl); ctx.stroke();

                // label
                const lbl = (tk["class"] || "person") + " #" + tk.track_id;
                ctx.font = "bold 9px monospace";
                const lw = ctx.measureText(lbl).width + 6;
                ctx.fillStyle = "rgba(" + rgb + ",0.85)";
                ctx.fillRect(tx, ty - 14, lw, 13);
                ctx.fillStyle = "#000";
                ctx.textAlign = "left"; ctx.textBaseline = "top";
                ctx.fillText(lbl, tx + 3, ty - 13);

                // velocity vector
                if (tk.vx !== undefined && tk.vy !== undefined) {
                    const vm = Math.sqrt(tk.vx * tk.vx + tk.vy * tk.vy);
                    if (vm > 0.15) {
                        const cx = tx + tw / 2, cy = ty + th / 2;
                        ctx.strokeStyle = "rgba(" + rgb + ",0.3)";
                        ctx.lineWidth = 1;
                        ctx.beginPath(); ctx.moveTo(cx, cy);
                        ctx.lineTo(cx + tk.vx * 25 * sx, cy + tk.vy * 25 * sy); ctx.stroke();
                    }
                }
            }
        }

        // ──────────── HUD OVERLAY ────────────
        // Semi-transparent header band
        ctx.fillStyle = hasRealVideo ? "rgba(0,0,0,0.55)" : "rgba(0,0,0,0.4)";
        ctx.fillRect(0, 0, w, 28);

        // REC (blink)
        if ((now / 800 | 0) % 2 === 0) {
            ctx.fillStyle = "#ef4444";
            ctx.beginPath(); ctx.arc(14, 16, 4, 0, 6.29); ctx.fill();
        }
        ctx.fillStyle = "rgba(239,68,68,0.85)";
        ctx.font = "bold 10px monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText("REC", 22, 16);

        // LIVE badge
        const aiActive = sd?.ai_active === true;
        ctx.fillStyle = hasRealVideo ? "rgba(52,211,153,1)" : "rgba(52,211,153,0.85)";
        ctx.font = "bold 9px monospace";
        if (hasRealVideo && aiActive) {
            ctx.fillText("\u25CF AI DETECT", 52, 16);
        } else if (hasRealVideo) {
            ctx.fillText("\u25CF CAMERA", 52, 16);
        } else {
            ctx.fillText("\u25CF AI SIM", 52, 16);
        }

        // Camera name
        ctx.fillStyle = "rgba(230,235,250,0.9)";
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "left"; ctx.textBaseline = "top";
        ctx.fillText((cam.name || camId).toUpperCase(), 120, 9);

        // FPS + latency (top-right)
        const fps = sd?.fps ?? cam.fps ?? 24;
        const lat = sd?.latency_ms ?? cam.latency_ms ?? 12;
        ctx.fillStyle = "rgba(180,186,210,0.8)";
        ctx.font = "10px monospace";
        ctx.textAlign = "right"; ctx.textBaseline = "top";
        ctx.fillText(fps.toFixed(1) + " fps | " + lat.toFixed(0) + " ms", w - 8, 8);

        // Bottom bar
        ctx.fillStyle = hasRealVideo ? "rgba(0,0,0,0.5)" : "rgba(0,0,0,0.3)";
        ctx.fillRect(0, h - 30, w, 30);

        // Track count
        ctx.fillStyle = "rgba(78,140,255,0.85)";
        ctx.font = "10px monospace";
        ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.fillText("Tracks: " + nTracks, 8, h - 8);

        // AI badge + detection info
        if (hasRealVideo && aiActive) {
            ctx.fillStyle = "rgba(52,211,153,0.85)";
            ctx.font = "bold 9px monospace";
            ctx.textAlign = "left";
            const emotionActive = sd?.emotion_active === true;
            const intentActive = sd?.intent_active === true;
            const modelLabel = intentActive ? "\u2713 YOLOv8s+POSE+EMO+INTENT" :
                               emotionActive ? "\u2713 YOLOv8s+POSE+EMO" : "\u2713 YOLOv8s+POSE";
            ctx.fillText(modelLabel, 8, h - 20);
            const persons = sd?.persons ?? nTracks;
            ctx.fillStyle = "rgba(78,140,255,0.85)";
            ctx.fillText("Persons: " + persons, emotionActive ? 145 : 110, h - 20);
            // Show pose count
            const poses = sd?.poses?.length ?? 0;
            if (poses > 0) {
                ctx.fillStyle = "rgba(251,191,36,0.85)";
                ctx.fillText("Poses: " + poses, emotionActive ? 215 : 180, h - 20);
            }
            // Show dominant emotion summary for detected persons
            const emos = sd?.emotions || [];
            if (emos.length > 0) {
                const emoCounts = {};
                for (const e of emos) {
                    const em = e.emotion || "neutral";
                    emoCounts[em] = (emoCounts[em] || 0) + 1;
                }
                const dominant = Object.entries(emoCounts).sort((a, b) => b[1] - a[1])[0];
                if (dominant) {
                    const emoColorMap = {
                        angry: "rgba(255,80,80,0.9)", fear: "rgba(255,255,0,0.9)",
                        happy: "rgba(80,255,80,0.9)", sad: "rgba(100,180,255,0.9)",
                        surprise: "rgba(255,100,255,0.9)", disgust: "rgba(255,165,0,0.9)",
                        neutral: "rgba(200,200,200,0.85)"
                    };
                    ctx.fillStyle = emoColorMap[dominant[0]] || "rgba(200,200,200,0.85)";
                    ctx.font = "bold 9px monospace";
                    const emoX = emotionActive ? 270 : 240;
                    ctx.fillText(dominant[0].toUpperCase() + "(" + dominant[1] + ")", emoX, h - 20);
                }
            }
            // Show highest intent level
            const intentList = sd?.intents || [];
            if (intentList.length > 0) {
                const intentOrder = ["threatening", "agitated", "nervous", "attentive", "calm"];
                const intentColorMap = {
                    threatening: "rgba(255,60,60,0.95)", agitated: "rgba(255,150,50,0.95)",
                    nervous: "rgba(255,255,50,0.9)", attentive: "rgba(100,180,255,0.85)",
                    calm: "rgba(80,220,80,0.8)"
                };
                let highestIntent = "calm";
                for (const il of intentList) {
                    const idx = intentOrder.indexOf(il.intent);
                    if (idx >= 0 && idx < intentOrder.indexOf(highestIntent)) {
                        highestIntent = il.intent;
                    }
                }
                if (highestIntent !== "calm") {
                    ctx.fillStyle = intentColorMap[highestIntent] || "rgba(200,200,200,0.85)";
                    ctx.font = "bold 9px monospace";
                    ctx.fillText("\u26A0 " + highestIntent.toUpperCase(), w - 120, h - 8);
                }
            }
        } else if (hasRealVideo) {
            ctx.fillStyle = "rgba(250,165,96,0.8)";
            ctx.font = "bold 9px monospace";
            ctx.textAlign = "left";
            ctx.fillText("LOADING AI...", 8, h - 20);
        } else {
            ctx.fillStyle = "rgba(167,139,250,0.7)";
            ctx.font = "bold 9px monospace";
            ctx.textAlign = "left";
            ctx.fillText("AI SIM", 8, h - 20);
            ctx.strokeStyle = "rgba(167,139,250,0.4)";
            ctx.lineWidth = 0.5;
            ctx.strokeRect(4, h - 28, 35, 14);
        }

        // Threat level meter (uses intent scores when available)
        const intentList2 = sd?.intents || [];
        let threatLevel = Math.min(nTracks / 10, 1);
        if (intentList2.length > 0) {
            const maxScore = Math.max(...intentList2.map(i => i.intent_score || 0));
            threatLevel = Math.max(threatLevel, maxScore);
        }
        const barW = 50, barH = 5, barX = w - barW - 8, barY = h - 20;
        ctx.fillStyle = "rgba(30,35,50,0.6)";
        ctx.fillRect(barX, barY, barW, barH);
        const threatR = Math.round(255 * threatLevel), threatG = Math.round(255 * (1 - threatLevel));
        ctx.fillStyle = "rgb(" + threatR + "," + threatG + ",50)";
        ctx.fillRect(barX, barY, barW * threatLevel, barH);
        ctx.fillStyle = "rgba(180,186,210,0.6)";
        ctx.font = "8px monospace";
        ctx.textAlign = "right"; ctx.textBaseline = "bottom";
        ctx.fillText("THREAT", w - 8, barY - 1);

        // Timestamp
        stampTime(ctx, w, h, now);

        // Update tile DOM
        const tcEl = canvas.closest(".camera-tile");
        if (tcEl) {
            const c1 = tcEl.querySelector(".track-count");
            if (c1) c1.textContent = nTracks;
            const c2 = tcEl.querySelector(".cam-fps");
            if (c2) c2.textContent = fps.toFixed(1) + " fps";
        }

        ctx.restore();
    }

    function stampTime(ctx, w, h, now) {
        const d = new Date();
        const ts = d.toLocaleTimeString("en-GB", { hour12: false }) + "." + String(now % 1000 | 0).padStart(3, "0");
        ctx.fillStyle = "rgba(180,186,210,0.6)";
        ctx.font = "10px monospace";
        ctx.textAlign = "right"; ctx.textBaseline = "bottom";
        ctx.fillText(ts, w - 8, h - 8);
    }

    /* ── animation loop ──────────────────────────────── */
    let lastT = 0;
    function animate(now) {
        const dt = lastT ? (now - lastT) / 1000 : 0.016;
        lastT = now;
        for (const [id, entry] of Object.entries(S.canvases)) {
            if (entry.canvas.isConnected) drawFrame(id, entry.canvas, entry.cam, now, dt);
        }
        if (S.anim) requestAnimationFrame(animate);
    }

    /* ═══════════════════════════════════════════════════
       WEBSOCKET — alerts & detection tracks
       ═══════════════════════════════════════════════════ */

    function connectAlerts() {
        if (S.wsAlerts && S.wsAlerts.readyState <= 1) return;
        try {
            const ws = new WebSocket(WS + "/ws/alerts");
            ws.onopen = () => { S.connected = true; updDot(); };
            ws.onmessage = e => {
                try {
                    const a = JSON.parse(e.data);
                    S.alerts.unshift(a);
                    if (S.alerts.length > 100) S.alerts.pop();
                    if (matchesAlertFilter(a)) {
                        renderAlertItem(a, true);
                    }
                    // Alarm handling
                    if (a.alarm) {
                        showAlarmBanner(a);
                    }
                    toast(
                        (a.event_type || "Alert").replace(/_/g, " "),
                        (a.camera_id || "?") + " \u2013 " + pct(a.probability || 0),
                        a.severity
                    );
                    if (S.metrics) {
                        S.metrics.total_alerts = (S.metrics.total_alerts || 0) + 1;
                        S.metrics.active_alerts = (S.metrics.active_alerts || 0) + 1;
                        if (a.severity === "critical") S.metrics.critical_count = (S.metrics.critical_count || 0) + 1;
                        if (a.alarm) S.metrics.alarm_count = (S.metrics.alarm_count || 0) + 1;
                    }
                    updMetrics();
                } catch (err) { console.error("[WS] parse", err); }
            };
            ws.onclose = () => { S.connected = false; updDot(); setTimeout(connectAlerts, 3000); };
            ws.onerror = () => ws.close();
            S.wsAlerts = ws;
        } catch { setTimeout(connectAlerts, 3000); }
    }

    function connectStream(camId) {
        if (S.wsStreams[camId]) return;
        try {
            const ws = new WebSocket(WS + "/ws/stream/" + camId);
            ws.onmessage = e => {
                try { S.serverData[camId] = JSON.parse(e.data); } catch {}
            };
            ws.onclose = () => { delete S.wsStreams[camId]; setTimeout(() => connectStream(camId), 3000); };
            ws.onerror = () => ws.close();
            S.wsStreams[camId] = ws;
        } catch {}
    }

    function updDot() {
        const d = $(".status-dot");
        if (d) d.className = "status-dot " + (S.connected ? "connected" : "disconnected");
    }

    /* ── REST polling fallback ───────────────────────── */
    async function pollCameraStates() {
        for (const cam of S.cameras) {
            const id = cam.camera_id || cam.id;
            if (cam.status !== "active") continue;
            if (S.serverData[id] && S.serverData[id].tracks) continue;
            const d = await api("/api/cameras/" + id + "/stream-state");
            if (d && d.tracks) S.serverData[id] = d;
        }
    }

    /* ═══════════════════════════════════════════════════
       CONNECT CAMERA MODAL — add real camera at runtime
       ═══════════════════════════════════════════════════ */

    function showConnectModal(camId) {
        // Remove existing modal
        let old = document.getElementById("connect-modal");
        if (old) old.remove();

        const modal = document.createElement("div");
        modal.id = "connect-modal";
        modal.className = "modal-overlay";
        modal.style.cssText = "display:flex;position:fixed;inset:0;z-index:1000;background:rgba(0,0,0,0.7);align-items:center;justify-content:center";
        modal.innerHTML = `
            <div style="background:var(--bg-panel);border:1px solid var(--border);border-radius:var(--radius-lg);padding:1.5rem;width:480px;max-width:90vw">
                <h3 style="color:var(--text-primary);margin-bottom:1rem">\u{1f3a5} Connect Camera: ${camId}</h3>
                <div style="display:grid;gap:.8rem">
                    <label style="color:var(--text-secondary);font-size:.85rem">Source Type
                        <select id="src-type" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                            <option value="rtsp">RTSP (IP Camera)</option>
                            <option value="webcam">Webcam (USB)</option>
                            <option value="file">Video File</option>
                            <option value="mjpeg">MJPEG Stream</option>
                            <option value="hls">HLS Stream</option>
                            <option value="cloud">Cloud Platform</option>
                        </select>
                    </label>
                    <label id="uri-label" style="color:var(--text-secondary);font-size:.85rem">URL / Path
                        <input id="src-uri" type="text" placeholder="rtsp://192.168.1.100:554/stream" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                    </label>
                    <div id="cloud-fields" style="display:none;grid-template-columns:1fr 1fr;gap:.5rem">
                        <label style="color:var(--text-secondary);font-size:.85rem">Platform
                            <select id="src-platform" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                                <option value="verkada">Verkada</option>
                                <option value="eagle_eye">Eagle Eye Networks</option>
                                <option value="rhombus">Rhombus</option>
                                <option value="angelcam">Angelcam</option>
                            </select>
                        </label>
                        <label style="color:var(--text-secondary);font-size:.85rem">API Key
                            <input id="src-apikey" type="password" placeholder="your-api-key" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                        </label>
                    </div>
                    <div style="display:flex;gap:.5rem;margin-top:.5rem">
                        <button id="btn-connect" class="btn btn-primary" style="flex:1">\u26A1 Connect</button>
                        <button id="btn-cancel" class="btn" style="flex:1">Cancel</button>
                    </div>
                    <div id="connect-status" style="color:var(--text-muted);font-size:.8rem;min-height:1.2rem"></div>
                </div>
            </div>`;
        document.body.appendChild(modal);

        // Toggle cloud fields
        const typeEl = modal.querySelector("#src-type");
        const cloudFields = modal.querySelector("#cloud-fields");
        const uriLabel = modal.querySelector("#uri-label");
        typeEl.addEventListener("change", () => {
            const v = typeEl.value;
            cloudFields.style.display = v === "cloud" ? "grid" : "none";
            if (v === "webcam") {
                modal.querySelector("#src-uri").placeholder = "0 (webcam index)";
                modal.querySelector("#src-uri").value = "0";
            } else if (v === "rtsp") {
                modal.querySelector("#src-uri").placeholder = "rtsp://192.168.1.100:554/stream";
            } else if (v === "file") {
                modal.querySelector("#src-uri").placeholder = "C:\\Videos\\surveillance.mp4";
            } else if (v === "mjpeg") {
                modal.querySelector("#src-uri").placeholder = "http://cam.example.com/mjpeg";
            } else if (v === "hls") {
                modal.querySelector("#src-uri").placeholder = "https://cam.example.com/live.m3u8";
            }
        });

        modal.querySelector("#btn-cancel").onclick = () => modal.remove();
        modal.addEventListener("click", e => { if (e.target === modal) modal.remove(); });

        modal.querySelector("#btn-connect").onclick = async () => {
            const statusEl = modal.querySelector("#connect-status");
            statusEl.textContent = "Connecting...";
            statusEl.style.color = "var(--warning)";

            const body = {
                camera_id: camId,
                name: S.canvases[camId]?.cam?.name || camId,
                source_type: typeEl.value,
                uri: modal.querySelector("#src-uri").value,
                platform: modal.querySelector("#src-platform")?.value || "",
                api_key: modal.querySelector("#src-apikey")?.value || "",
            };

            const res = await api("/api/video/sources", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });

            if (res && res.status === "ok") {
                statusEl.textContent = "\u2705 Connected! Starting live feed...";
                statusEl.style.color = "var(--success)";
                // Start video WebSocket for this camera
                connectVideoFeed(camId);
                setTimeout(() => modal.remove(), 1500);
                toast("Camera Connected", camId + " — " + body.source_type, "low");
            } else {
                statusEl.textContent = "\u274C Failed to connect. Check URL/credentials.";
                statusEl.style.color = "var(--danger)";
            }
        };
    }

    /* ═══════════════════════════════════════════════════
       FULLSCREEN CAMERA VIEW
       ═══════════════════════════════════════════════════ */

    let fullscreenCamId = null;
    let fullscreenAnim = null;

    function openFullscreen(camId, cam) {
        // Remove existing overlay
        closeFullscreen();

        fullscreenCamId = camId;

        const overlay = document.createElement("div");
        overlay.id = "fullscreen-overlay";
        overlay.className = "fullscreen-overlay";
        overlay.innerHTML =
            '<div class="fullscreen-topbar">' +
            '<div class="fullscreen-cam-info">' +
            '<span class="fullscreen-cam-name">' + (cam.name || camId) + '</span>' +
            '<span class="fullscreen-cam-id">' + camId + '</span>' +
            '</div>' +
            '<div class="fullscreen-controls">' +
            '<button class="btn btn-sm fullscreen-native-btn" title="Browser Fullscreen">&#x2922;</button>' +
            '<button class="btn btn-sm fullscreen-close-btn" title="Close">&times;</button>' +
            '</div>' +
            '</div>' +
            '<div class="fullscreen-canvas-wrap"><canvas id="cv-fullscreen"></canvas></div>' +
            '<div class="fullscreen-bottombar">' +
            '<span class="fullscreen-tracks">Tracks: 0</span>' +
            '<span class="fullscreen-status">LIVE</span>' +
            '<span class="fullscreen-emotions"></span>' +
            '<span class="fullscreen-intents"></span>' +
            '<span class="fullscreen-time"></span>' +
            '</div>';
        document.body.appendChild(overlay);

        // Close button
        overlay.querySelector(".fullscreen-close-btn").addEventListener("click", closeFullscreen);
        // ESC key
        overlay._escHandler = (e) => { if (e.key === "Escape") closeFullscreen(); };
        document.addEventListener("keydown", overlay._escHandler);
        // Click outside canvas closes
        overlay.addEventListener("click", (e) => { if (e.target === overlay) closeFullscreen(); });
        // Native browser fullscreen
        overlay.querySelector(".fullscreen-native-btn").addEventListener("click", () => {
            if (overlay.requestFullscreen) overlay.requestFullscreen();
            else if (overlay.webkitRequestFullscreen) overlay.webkitRequestFullscreen();
            else if (overlay.msRequestFullscreen) overlay.msRequestFullscreen();
        });

        // Start render loop for fullscreen canvas
        const fsCv = document.getElementById("cv-fullscreen");
        let lastT = 0;
        function fsAnimate(now) {
            if (!fullscreenCamId) return;
            const dt = lastT ? (now - lastT) / 1000 : 0.016;
            lastT = now;
            drawFullscreenFrame(camId, fsCv, cam, now, dt);
            fullscreenAnim = requestAnimationFrame(fsAnimate);
        }
        fullscreenAnim = requestAnimationFrame(fsAnimate);
    }

    function closeFullscreen() {
        fullscreenCamId = null;
        if (fullscreenAnim) { cancelAnimationFrame(fullscreenAnim); fullscreenAnim = null; }
        const overlay = document.getElementById("fullscreen-overlay");
        if (overlay) {
            if (overlay._escHandler) document.removeEventListener("keydown", overlay._escHandler);
            // Exit native fullscreen if active
            if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
            overlay.remove();
        }
    }
    window.closeFullscreen = closeFullscreen;

    function drawFullscreenFrame(camId, canvas, cam, now, dt) {
        const wrap = canvas.parentElement;
        if (!wrap) return;
        const maxW = wrap.clientWidth;
        const maxH = wrap.clientHeight;
        // Maintain 16:9 ratio
        let w = maxW;
        let h = Math.round(w * 9 / 16);
        if (h > maxH) { h = maxH; w = Math.round(h * 16 / 9); }

        const dpr = window.devicePixelRatio || 1;
        const bw = Math.round(w * dpr), bh = Math.round(h * dpr);
        if (canvas.width !== bw || canvas.height !== bh) {
            canvas.width = bw; canvas.height = bh;
            canvas.style.width = w + "px";
            canvas.style.height = h + "px";
        }

        // Reuse the main drawFrame — it handles everything
        drawFrame(camId, canvas, cam, now, dt);

        // Update bottom bar info
        const overlay = document.getElementById("fullscreen-overlay");
        if (overlay) {
            const sd = S.serverData[camId];
            const nTracks = sd?.tracks?.length || 0;
            const trEl = overlay.querySelector(".fullscreen-tracks");
            if (trEl) trEl.textContent = "Tracks: " + nTracks;
            const tmEl = overlay.querySelector(".fullscreen-time");
            if (tmEl) tmEl.textContent = new Date().toLocaleTimeString("en-GB", { hour12: false });
            const stEl = overlay.querySelector(".fullscreen-status");
            if (stEl) {
                const hasVideo = !!S.videoFrames[camId];
                stEl.textContent = hasVideo ? "LIVE FEED" : "AI SIM";
                stEl.style.color = hasVideo ? "var(--success)" : "var(--info)";
            }
            // Emotion summary in fullscreen
            const emoEl = overlay.querySelector(".fullscreen-emotions");
            if (emoEl) {
                const emos = sd?.emotions || [];
                if (emos.length > 0) {
                    const parts = emos.map(e => {
                        const icon = e.icon || "😐";
                        const em = (e.emotion || "neutral").toUpperCase();
                        const pct = Math.round((e.confidence || 0) * 100);
                        const beh = e.behavior || "normal";
                        const cls = beh === "aggressive" ? "emo-aggressive" :
                                    beh === "distressed" ? "emo-distressed" :
                                    beh === "suspicious" ? "emo-suspicious" : "emo-normal";
                        const trend = e.trend || "stable";
                        const trendIcon = trend === "escalating" ? " \u2B06" : trend === "rising" ? " \u2197" :
                                          trend === "falling" ? " \u2198" : "";
                        return `<span class="emo-tag ${cls}">${icon} #${e.track_id} ${em} ${pct}%${trendIcon}</span>`;
                    });
                    emoEl.innerHTML = parts.join(" ");
                } else {
                    emoEl.textContent = "";
                }
            }
            // Intent predictions in fullscreen
            const intentEl = overlay.querySelector(".fullscreen-intents");
            if (intentEl) {
                const intents = sd?.intents || [];
                if (intents.length > 0) {
                    const parts = intents.map(i => {
                        const icon = i.icon || "\uD83D\uDFE2";
                        const label = (i.label || "CALM");
                        const pct = Math.round((i.intent_score || 0) * 100);
                        const pred = i.prediction || "";
                        const intent = i.intent || "calm";
                        const cls = intent === "threatening" ? "intent-threatening" :
                                    intent === "agitated" ? "intent-agitated" :
                                    intent === "nervous" ? "intent-nervous" :
                                    intent === "attentive" ? "intent-attentive" : "intent-calm";
                        return `<span class="intent-tag ${cls}" title="${pred}">${icon} #${i.track_id} ${label} ${pct}%` +
                               (intent !== "calm" ? ` \u2022 ${pred}` : "") + `</span>`;
                    });
                    intentEl.innerHTML = parts.join(" ");
                } else {
                    intentEl.textContent = "";
                }
            }
        }
    }

    /* ═══════════════════════════════════════════════════
       DATA FETCH
       ═══════════════════════════════════════════════════ */

    async function fetchCameras() {
        const d = await api("/api/cameras");
        if (d) { S.cameras = Array.isArray(d) ? d : (d.cameras || []); renderCameras(); }
    }
    async function fetchAlerts() {
        const d = await api("/api/alerts?limit=50");
        if (d) { S.alerts = Array.isArray(d) ? d : (d.alerts || []); renderAlerts(); }
    }
    async function fetchMetrics() {
        const d = await api("/api/alerts/stats");
        if (d) { S.metrics = d; updMetrics(); }
    }
    async function fetchTimeline() {
        const d = await api("/api/analytics/timeline?hours=24&bucket=hour");
        if (d) renderTimeline(Array.isArray(d) ? d : (d.buckets || []));
    }
    async function fetchDistribution() {
        const d = await api("/api/analytics/stats");
        if (d) renderDistribution(d);
    }

    /* Check which cameras have real video sources */
    async function checkVideoSources() {
        const d = await api("/api/video/sources");
        if (d && d.sources) {
            for (const [camId, info] of Object.entries(d.sources)) {
                if (info.connected) {
                    connectVideoFeed(camId);
                }
            }
        }
    }

    /* ═══════════════════════════════════════════════════
       RENDER: CAMERAS
       ═══════════════════════════════════════════════════ */

    function renderCameras() {
        const grid = $(".camera-grid");
        if (!grid) return;
        grid.innerHTML = "";
        if (!S.cameras.length) { grid.innerHTML = '<div class="empty-state">No cameras configured</div>'; return; }

        for (const cam of S.cameras) {
            const id = cam.camera_id || cam.id;
            const active = cam.status === "active";
            const tile = document.createElement("div");
            tile.className = "camera-tile";
            tile.dataset.camera = id;
            tile.innerHTML =
                '<div class="video-container"><canvas id="cv-' + id + '"></canvas>' +
                '<div class="tile-header"><span class="cam-name">' + (cam.name || id) + '</span>' +
                '<span class="cam-fps" style="color:' + (active ? "var(--success)" : "var(--text-muted)") + '">' +
                (cam.fps ? cam.fps.toFixed(1) + " fps" : "--") + '</span></div></div>' +
                '<div class="tile-footer">' +
                '<span>Tracks: <span class="track-count">' + (cam.active_tracks || 0) + '</span></span>' +
                '<span class="source-badge sim">AI SIM</span>' +
                '<button class="btn-fullscreen" title="Fullscreen">&#x26F6;</button>' +
                '<button class="btn-connect" title="Connect real camera">\u{1f3a5}</button>' +
                '<span class="badge ' + (active ? "badge-active" : "badge-resolved") + '">' +
                (cam.status || "unknown") + '</span></div>';
            grid.appendChild(tile);

            // Fullscreen button
            const fsBtn = tile.querySelector(".btn-fullscreen");
            if (fsBtn) fsBtn.addEventListener("click", (e) => { e.stopPropagation(); openFullscreen(id, cam); });

            // Connect camera button
            const btn = tile.querySelector(".btn-connect");
            if (btn) btn.addEventListener("click", () => showConnectModal(id));

            const cv = tile.querySelector("canvas");
            if (cv) {
                S.canvases[id] = { canvas: cv, cam };
                if (active) {
                    initLocalSim(id);
                    connectStream(id);    // detection tracks
                    connectVideoFeed(id); // real video (if source configured)
                }
            }
        }

        if (!S.anim) { S.anim = true; requestAnimationFrame(animate); }
        setTimeout(pollCameraStates, 2000);
    }

    /* ═══════════════════════════════════════════════════
       RENDER: ALERTS
       ═══════════════════════════════════════════════════ */

    function renderAlerts() {
        const list = $(".alert-list");
        if (!list) return;
        list.innerHTML = "";
        const filtered = S.alerts.filter(a => matchesAlertFilter(a));
        if (!filtered.length) { list.innerHTML = '<div class="empty-state">No alerts' + (S.alertFilter.camera !== "all" || S.alertFilter.lobby !== "all" ? ' matching filter' : '') + '</div>'; return; }
        const bc = document.getElementById("alert-count");
        if (bc) bc.textContent = filtered.length;
        filtered.slice(0, 50).forEach(a => renderAlertItem(a));
    }

    function renderAlertItem(a, prepend) {
        const list = $(".alert-list");
        if (!list) return;
        const empty = list.querySelector(".empty-state");
        if (empty) empty.remove();

        const el = document.createElement("div");
        el.className = "alert-item " + sevClass(a.severity);
        el.dataset.id = a.id || a.alert_id || "";
        const eName = (a.event_type || "unknown").replace(/_/g, " ");
        const time = a.created_at || a.start_time || a.timestamp || new Date().toISOString();
        const isAI = a.source === "ai_detection";
        const isAlarm = a.alarm === true;
        const srcBadge = isAI
            ? '<span style="color:#34d399;font-size:0.7rem;font-weight:bold;margin-left:0.3rem">AI</span>'
            : '<span style="color:#a78bfa;font-size:0.7rem;margin-left:0.3rem">SIM</span>';
        const alarmBadge = isAlarm
            ? '<span style="color:#ef4444;font-size:0.7rem;font-weight:bold;margin-left:0.3rem;animation:alarm-pulse 1s infinite">&#x1f6a8; ALARM</span>'
            : '';
        el.innerHTML =
            '<div class="alert-header"><span class="alert-type">' + eName + srcBadge + alarmBadge +
            '</span><span class="alert-time">' + relTime(time) + '</span></div>' +
            '<div class="alert-details">' + (a.camera_id || "?") +
            ' <span class="badge badge-' + (a.severity || "low").toLowerCase() + '">' + (a.severity || "low") + '</span></div>' +
            '<div class="alert-prob">Confidence: ' + pct(a.probability || 0) + '</div>' +
            (a.explanation ? '<div class="alert-explanation" style="font-size:0.75rem;color:var(--text-muted);margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">' + a.explanation + '</div>' : '');
        el.onclick = () => showDetail(a);
        if (prepend) { list.prepend(el); while (list.children.length > 50) list.lastChild.remove(); }
        else list.appendChild(el);
        const bc = document.getElementById("alert-count");
        if (bc) bc.textContent = S.alerts.length;
    }

    function showDetail(a) {
        const modal = $("#incident-modal"), body = $("#modal-body");
        if (!modal || !body) return;
        const trk = a.involved_track_ids || a.track_ids || [];
        body.innerHTML =
            '<div style="display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin-bottom:1rem">' +
            '<div><strong>Type:</strong> ' + (a.event_type || "").replace(/_/g, " ") + '</div>' +
            '<div><strong>Severity:</strong> <span class="badge badge-' + (a.severity || "low").toLowerCase() + '">' + a.severity + '</span></div>' +
            '<div><strong>Camera:</strong> ' + (a.camera_id || "?") + '</div>' +
            '<div><strong>Confidence:</strong> ' + pct(a.probability || 0) + '</div>' +
            '<div><strong>Tracks:</strong> ' + (trk.join(", ") || "N/A") + '</div>' +
            '<div><strong>Time:</strong> ' + (a.start_time || a.created_at || "N/A") + '</div>' +
            '<div><strong>Duration:</strong> ' + (a.duration ? a.duration.toFixed(1) + "s" : "N/A") + '</div>' +
            '<div><strong>Status:</strong> ' + (a.status || "active") + '</div></div>' +
            '<div><strong>Explanation:</strong></div>' +
            '<p style="color:var(--text-secondary);margin-top:.3rem">' + (a.explanation || "No explanation available.") + '</p>' +
            '<div style="margin-top:1rem;display:flex;gap:.5rem">' +
            '<button class="btn btn-primary btn-sm" onclick="ackAlert(\'' + (a.id || a.alert_id) + '\')">Acknowledge</button>' +
            '<button class="btn btn-sm" onclick="resAlert(\'' + (a.id || a.alert_id) + '\')">Resolve</button>' +
            '<button class="btn btn-danger btn-sm" onclick="falseAlm(\'' + (a.id || a.alert_id) + '\')">False Alarm</button></div>';
        modal.style.display = "flex";
    }

    window.closeModal = () => { const m = $("#incident-modal"); if (m) m.style.display = "none"; };
    window.ackAlert = async id => { await api("/api/alerts/" + id + "/acknowledge"); closeModal(); toast("Acknowledged", id.substring(0, 8) + "..."); };
    window.resAlert = async id => { await api("/api/alerts/" + id + "/resolve"); closeModal(); toast("Resolved", id.substring(0, 8) + "...", "low"); };
    window.falseAlm = async id => { await api("/api/alerts/" + id + "/false-alarm"); closeModal(); toast("False Alarm", id.substring(0, 8) + "...", "medium"); };

    /* ═══════════════════════════════════════════════════
       RENDER: METRICS
       ═══════════════════════════════════════════════════ */

    function updMetrics() {
        const m = S.metrics;
        const sv = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
        sv("metric-total", m.total_alerts ?? S.alerts.length);
        sv("metric-active", m.active_alerts ?? S.alerts.filter(a => a.status === "active").length);
        sv("metric-critical", m.critical_count ?? (m.events_by_severity?.critical || 0));
        sv("metric-cameras", m.active_cameras ?? S.cameras.filter(c => c.status === "active").length);
        sv("metric-fps", m.avg_fps ? m.avg_fps.toFixed(1) : "--");
        sv("metric-alarms", m.alarm_count ?? S.alerts.filter(a => a.alarm).length);
        const bc = document.getElementById("alert-count");
        if (bc) bc.textContent = m.active_alerts ?? S.alerts.length;
        const lu = document.getElementById("last-update");
        if (lu) lu.textContent = "Last update: " + new Date().toLocaleTimeString();
    }

    /* ═══════════════════════════════════════════════════
       CHARTS (Chart.js)
       ═══════════════════════════════════════════════════ */

    function chartDef() {
        return {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { labels: { color: "#8a92a8", font: { size: 11 } } } },
            scales: {
                x: { ticks: { color: "#5c6380" }, grid: { color: "rgba(46,52,80,.5)" } },
                y: { ticks: { color: "#5c6380" }, grid: { color: "rgba(46,52,80,.5)" } },
            },
        };
    }

    function renderTimeline(bk) {
        const cv = document.getElementById("timeline-chart");
        if (!cv || typeof Chart === "undefined") return;
        if (S.charts.tl) S.charts.tl.destroy();
        S.charts.tl = new Chart(cv.getContext("2d"), {
            type: "line",
            data: { labels: bk.map(b => b.label || b.time || ""), datasets: [{ label: "Events", data: bk.map(b => b.count || 0), borderColor: "#4e8cff", backgroundColor: "rgba(78,140,255,.1)", fill: true, tension: .3, pointRadius: 2 }] },
            options: chartDef(),
        });
    }

    function renderDistribution(stats) {
        const cv = document.getElementById("distribution-chart");
        if (!cv || typeof Chart === "undefined") return;
        const labels = [], vals = [];
        const colors = ["#ef4444", "#f97316", "#eab308", "#34d399", "#60a5fa"];
        const types = stats.by_type || stats.event_types || stats.events_by_type || {};
        Object.entries(types).forEach(([k, v]) => { labels.push(k.replace(/_/g, " ")); vals.push(typeof v === "number" ? v : v.count || 0); });
        if (!labels.length) return;
        if (S.charts.dist) S.charts.dist.destroy();
        S.charts.dist = new Chart(cv.getContext("2d"), {
            type: "doughnut",
            data: { labels, datasets: [{ data: vals, backgroundColor: colors.slice(0, vals.length), borderWidth: 0 }] },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "right", labels: { color: "#8a92a8", font: { size: 11 }, padding: 12 } } } },
        });
    }

    /* ═══════════════════════════════════════════════════
       HEATMAP
       ═══════════════════════════════════════════════════ */

    async function loadHeatmaps() {
        const section = $(".heatmap-grid");
        if (!section) return;
        for (const cam of S.cameras) {
            const id = cam.camera_id || cam.id;
            if (cam.status !== "active") continue;
            const data = await api("/api/analytics/heatmap/" + id);
            if (data) {
                let tile = section.querySelector("[data-camera='" + id + "']");
                if (!tile) {
                    tile = document.createElement("div"); tile.className = "heatmap-tile"; tile.dataset.camera = id;
                    tile.innerHTML = '<div class="heatmap-header">' + (cam.name || id) + '</div><canvas></canvas>';
                    section.appendChild(tile);
                }
                const hcv = tile.querySelector("canvas");
                if (hcv) renderHeatmap(data, hcv);
            }
        }
    }

    function renderHeatmap(data, canvas) {
        const ctx = canvas.getContext("2d");
        const w = canvas.width = canvas.clientWidth || 300, h = canvas.height = canvas.clientHeight || 200;
        ctx.clearRect(0, 0, w, h);
        const grid = data.grid || data.data || data;
        if (!Array.isArray(grid) || !grid.length) return;
        const rows = grid.length, cols = grid[0]?.length || 1;
        const cw = w / cols, ch = h / rows;
        let mx = 0;
        for (const row of grid) for (const v of row) if (v > mx) mx = v;
        if (!mx) mx = 1;
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
            const i = (grid[r][c] || 0) / mx;
            ctx.fillStyle = "hsla(" + ((1 - i) * 240) + ",90%,50%," + (0.1 + i * 0.7) + ")";
            ctx.fillRect(c * cw, r * ch, cw + 1, ch + 1);
        }
    }

    /* ═══════════════════════════════════════════════════
       RECORDINGS PANEL
       ═══════════════════════════════════════════════════ */

    async function fetchRecordings() {
        const stats = await api("/api/recordings/stats");
        if (stats && stats.status !== "not_available") {
            const sc = document.getElementById("rec-clip-count");
            const ss = document.getElementById("rec-total-size");
            const sa = document.getElementById("rec-active");
            if (sc) sc.textContent = stats.total_clips || 0;
            if (ss) ss.textContent = (stats.total_size_mb || 0) + " MB";
            if (sa) sa.textContent = stats.active_recordings || 0;
        }

        const data = await api("/api/recordings/clips?limit=20");
        const list = document.getElementById("recordings-list");
        if (!list) return;
        if (!data || !data.clips || data.clips.length === 0) {
            list.innerHTML = '<div class="empty-state">No recordings yet</div>';
            return;
        }

        list.innerHTML = "";
        for (const clip of data.clips) {
            const el = document.createElement("div");
            el.className = "recording-item";
            el.style.cssText = "display:flex;align-items:center;gap:1rem;padding:0.6rem 1rem;border-bottom:1px solid var(--border)";
            const sizeMb = ((clip.size_bytes || 0) / (1024*1024)).toFixed(1);
            const time = clip.created_at ? new Date(clip.created_at).toLocaleString() : "--";
            el.innerHTML =
                '<span style="color:var(--danger)">&#x25CF;</span>' +
                '<span style="flex:1;color:var(--text-primary);font-size:0.85rem">' + (clip.camera_id || "?") + '</span>' +
                '<span style="color:var(--text-secondary);font-size:0.8rem">' + time + '</span>' +
                '<span style="color:var(--text-muted);font-size:0.8rem">' + sizeMb + ' MB</span>' +
                '<a href="/api/recordings/clips/' + clip.clip_id + '/download" class="btn btn-sm" style="font-size:0.75rem">&#x2B07; Download</a>';
            list.appendChild(el);
        }
    }

    /* ═══════════════════════════════════════════════════
       ZONE MANAGEMENT
       ═══════════════════════════════════════════════════ */

    async function fetchZones() {
        const data = await api("/api/recordings/zones");
        const list = document.getElementById("zone-list");
        if (!list) return;
        if (!data || !data.zones || data.zones.length === 0) {
            list.innerHTML = '<div class="empty-state">No zones configured. Add restricted areas, loitering zones, or crowd limits.</div>';
            return;
        }

        list.innerHTML = "";
        for (const zone of data.zones) {
            const el = document.createElement("div");
            el.className = "zone-item";
            el.style.cssText = "display:flex;align-items:center;gap:1rem;padding:0.6rem 1rem;border-bottom:1px solid var(--border)";
            const typeColor = zone.type === "restricted" ? "var(--danger)" : zone.type === "loitering" ? "var(--warning)" : "var(--info)";
            el.innerHTML =
                '<span style="color:' + typeColor + ';font-weight:bold;text-transform:uppercase;font-size:0.75rem">' + zone.type + '</span>' +
                '<span style="flex:1;color:var(--text-primary);font-size:0.85rem">' + (zone.name || zone.zone_id) + '</span>' +
                '<span style="color:var(--text-secondary);font-size:0.8rem">Camera: ' + zone.camera_id + '</span>' +
                '<button class="btn btn-danger btn-sm" style="font-size:0.7rem" onclick="deleteZone(\'' + zone.zone_id + '\')">&times; Remove</button>';
            list.appendChild(el);
        }
    }

    window.deleteZone = async function(zoneId) {
        await api("/api/recordings/zones/" + zoneId, { method: "DELETE" });
        toast("Zone Removed", zoneId, "low");
        fetchZones();
    };

    /* ═══════════════════════════════════════════════════
       LOBBY MANAGEMENT
       ═══════════════════════════════════════════════════ */

    async function fetchLobbies() {
        const data = await api("/api/recordings/lobbies");
        if (!data) return;
        S.lobbies = data.lobbies || [];
        renderLobbies();
        updateLobbyFilter();
    }

    function renderLobbies() {
        const list = document.getElementById("lobby-list");
        if (!list) return;
        if (!S.lobbies.length) {
            list.innerHTML = '<div class="empty-state">No lobbies configured. Group cameras into lobbies for organized monitoring.</div>';
            return;
        }
        list.innerHTML = "";
        for (const lobby of S.lobbies) {
            const el = document.createElement("div");
            el.className = "lobby-item";
            el.style.cssText = "display:flex;align-items:center;gap:1rem;padding:0.6rem 1rem;border-bottom:1px solid var(--border)";
            el.innerHTML =
                '<span style="color:var(--accent);font-weight:bold;font-size:0.85rem">' + lobby.name + '</span>' +
                '<span style="flex:1;color:var(--text-secondary);font-size:0.8rem">' + lobby.camera_ids.length + ' cameras: ' + lobby.camera_ids.join(", ") + '</span>' +
                '<span style="color:var(--text-muted);font-size:0.75rem">' + (lobby.description || "") + '</span>' +
                '<button class="btn btn-danger btn-sm" style="font-size:0.7rem" onclick="deleteLobby(\'' + lobby.lobby_id + '\')">&times; Remove</button>';
            list.appendChild(el);
        }
    }

    function updateLobbyFilter() {
        const sel = document.getElementById("alert-lobby-filter");
        if (!sel) return;
        const curr = sel.value;
        sel.innerHTML = '<option value="all">All Lobbies</option>';
        for (const lobby of S.lobbies) {
            const opt = document.createElement("option");
            opt.value = lobby.lobby_id;
            opt.textContent = lobby.name;
            sel.appendChild(opt);
        }
        sel.value = curr;
    }

    function updateCameraFilter() {
        const sel = document.getElementById("alert-camera-filter");
        if (!sel) return;
        const curr = sel.value;
        sel.innerHTML = '<option value="all">All Cameras</option>';
        for (const cam of S.cameras) {
            const id = cam.camera_id || cam.id;
            const opt = document.createElement("option");
            opt.value = id;
            opt.textContent = cam.name || id;
            sel.appendChild(opt);
        }
        sel.value = curr;
    }

    window.deleteLobby = async function(lobbyId) {
        await api("/api/recordings/lobbies/" + lobbyId, { method: "DELETE" });
        toast("Lobby Removed", lobbyId, "low");
        fetchLobbies();
    };

    function showAddLobbyModal() {
        let old = document.getElementById("lobby-modal");
        if (old) old.remove();

        const camCheckboxes = S.cameras.map(c => {
            const id = c.camera_id || c.id;
            return '<label style="display:flex;align-items:center;gap:0.4rem;color:var(--text-secondary);font-size:0.85rem">' +
                '<input type="checkbox" value="' + id + '" class="lobby-cam-cb"> ' + (c.name || id) + '</label>';
        }).join("");

        const modal = document.createElement("div");
        modal.id = "lobby-modal";
        modal.style.cssText = "display:flex;position:fixed;inset:0;z-index:1000;background:rgba(0,0,0,0.7);align-items:center;justify-content:center";
        modal.innerHTML = `
            <div style="background:var(--bg-panel);border:1px solid var(--border);border-radius:var(--radius-lg);padding:1.5rem;width:500px;max-width:90vw">
                <h3 style="color:var(--text-primary);margin-bottom:1rem">\u{1f3db} Add Camera Lobby</h3>
                <div style="display:grid;gap:.8rem">
                    <label style="color:var(--text-secondary);font-size:.85rem">Lobby Name
                        <input id="lobby-name" type="text" placeholder="Main Entrance Group" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                    </label>
                    <label style="color:var(--text-secondary);font-size:.85rem">Description
                        <input id="lobby-desc" type="text" placeholder="Cameras covering the main entrance area" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                    </label>
                    <div style="color:var(--text-secondary);font-size:.85rem">
                        <span>Select Cameras:</span>
                        <div id="lobby-cameras" style="display:grid;grid-template-columns:1fr 1fr;gap:0.3rem;margin-top:0.3rem;max-height:200px;overflow-y:auto;padding:0.5rem;background:var(--bg-card);border:1px solid var(--border);border-radius:var(--radius-sm)">
                            ${camCheckboxes || '<span style="color:var(--text-muted)">No cameras available</span>'}
                        </div>
                    </div>
                    <div style="display:flex;gap:.5rem;margin-top:.5rem">
                        <button id="btn-save-lobby" class="btn btn-primary" style="flex:1">\u2705 Create Lobby</button>
                        <button id="btn-cancel-lobby" class="btn" style="flex:1">Cancel</button>
                    </div>
                    <div id="lobby-status" style="color:var(--text-muted);font-size:.8rem;min-height:1.2rem"></div>
                </div>
            </div>`;
        document.body.appendChild(modal);

        modal.querySelector("#btn-cancel-lobby").onclick = () => modal.remove();
        modal.addEventListener("click", e => { if (e.target === modal) modal.remove(); });

        modal.querySelector("#btn-save-lobby").onclick = async () => {
            const statusEl = modal.querySelector("#lobby-status");
            const name = modal.querySelector("#lobby-name").value.trim();
            const desc = modal.querySelector("#lobby-desc").value.trim();
            const cbs = modal.querySelectorAll(".lobby-cam-cb:checked");
            const camIds = Array.from(cbs).map(cb => cb.value);

            if (!name) { statusEl.textContent = "Please enter a lobby name."; statusEl.style.color = "var(--danger)"; return; }
            if (!camIds.length) { statusEl.textContent = "Select at least one camera."; statusEl.style.color = "var(--danger)"; return; }

            const body = {
                lobby_id: "lobby-" + Date.now(),
                name: name,
                camera_ids: camIds,
                description: desc,
            };

            const res = await api("/api/recordings/lobbies", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(body),
            });

            if (res && res.status === "created") {
                statusEl.textContent = "\u2705 Lobby created!";
                statusEl.style.color = "var(--success)";
                fetchLobbies();
                setTimeout(() => modal.remove(), 1000);
                toast("Lobby Created", name + " (" + camIds.length + " cameras)", "low");
            } else {
                statusEl.textContent = "\u274C Failed to create lobby.";
                statusEl.style.color = "var(--danger)";
            }
        };
    }

    function showAddZoneModal() {
        let old = document.getElementById("zone-modal");
        if (old) old.remove();

        const camOptions = S.cameras.map(c => {
            const id = c.camera_id || c.id;
            return '<option value="' + id + '">' + (c.name || id) + '</option>';
        }).join("");

        const modal = document.createElement("div");
        modal.id = "zone-modal";
        modal.style.cssText = "display:flex;position:fixed;inset:0;z-index:1000;background:rgba(0,0,0,0.7);align-items:center;justify-content:center";
        modal.innerHTML = `
            <div style="background:var(--bg-panel);border:1px solid var(--border);border-radius:var(--radius-lg);padding:1.5rem;width:500px;max-width:90vw">
                <h3 style="color:var(--text-primary);margin-bottom:1rem">\u{1f6a7} Add Alert Zone</h3>
                <div style="display:grid;gap:.8rem">
                    <label style="color:var(--text-secondary);font-size:.85rem">Zone Name
                        <input id="zone-name" type="text" placeholder="Server Room" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                    </label>
                    <label style="color:var(--text-secondary);font-size:.85rem">Camera
                        <select id="zone-camera" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">${camOptions}</select>
                    </label>
                    <label style="color:var(--text-secondary);font-size:.85rem">Zone Type
                        <select id="zone-type" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                            <option value="restricted">Restricted Area</option>
                            <option value="loitering">Loitering Zone</option>
                            <option value="crowd">Crowd Limit Zone</option>
                        </select>
                    </label>
                    <label style="color:var(--text-secondary);font-size:.85rem">Polygon Points (JSON: [[x,y], ...])
                        <textarea id="zone-polygon" rows="3" placeholder="[[100,100],[400,100],[400,300],[100,300]]" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem;font-family:monospace"></textarea>
                    </label>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:.5rem">
                        <label style="color:var(--text-secondary);font-size:.85rem">Max Persons (crowd)
                            <input id="zone-max" type="number" value="5" min="1" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                        </label>
                        <label style="color:var(--text-secondary);font-size:.85rem">Dwell Time (sec)
                            <input id="zone-dwell" type="number" value="120" min="10" style="width:100%;padding:.4rem;background:var(--bg-card);color:var(--text-primary);border:1px solid var(--border);border-radius:var(--radius-sm);margin-top:.3rem">
                        </label>
                    </div>
                    <div style="display:flex;gap:.5rem;margin-top:.5rem">
                        <button id="btn-save-zone" class="btn btn-primary" style="flex:1">\u2705 Save Zone</button>
                        <button id="btn-cancel-zone" class="btn" style="flex:1">Cancel</button>
                    </div>
                    <div id="zone-status" style="color:var(--text-muted);font-size:.8rem;min-height:1.2rem"></div>
                </div>
            </div>`;
        document.body.appendChild(modal);

        modal.querySelector("#btn-cancel-zone").onclick = () => modal.remove();
        modal.addEventListener("click", e => { if (e.target === modal) modal.remove(); });

        modal.querySelector("#btn-save-zone").onclick = async () => {
            const statusEl = modal.querySelector("#zone-status");
            try {
                const polygon = JSON.parse(modal.querySelector("#zone-polygon").value);
                const body = {
                    zone_id: "zone-" + Date.now(),
                    camera_id: modal.querySelector("#zone-camera").value,
                    name: modal.querySelector("#zone-name").value,
                    zone_type: modal.querySelector("#zone-type").value,
                    polygon: polygon,
                    max_persons: parseInt(modal.querySelector("#zone-max").value) || 5,
                    dwell_time_seconds: parseInt(modal.querySelector("#zone-dwell").value) || 120,
                };

                const res = await api("/api/recordings/zones", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(body),
                });

                if (res && res.status === "created") {
                    statusEl.textContent = "\u2705 Zone created!";
                    statusEl.style.color = "var(--success)";
                    fetchZones();
                    setTimeout(() => modal.remove(), 1000);
                    toast("Zone Added", body.name + " (" + body.zone_type + ")", "low");
                } else {
                    statusEl.textContent = "\u274C Failed to create zone.";
                    statusEl.style.color = "var(--danger)";
                }
            } catch (err) {
                statusEl.textContent = "\u274C Invalid polygon JSON: " + err.message;
                statusEl.style.color = "var(--danger)";
            }
        };
    }

    /* ═══════════════════════════════════════════════════
       AI DETECTOR INFO
       ═══════════════════════════════════════════════════ */

    async function fetchDetectorInfo() {
        const data = await api("/api/video/detector");
        if (!data) return;
        const sv = (id, v) => { const e = document.getElementById(id); if (e) e.textContent = v; };
        sv("ai-model", data.model || "Not loaded");
        sv("ai-device", data.device || "--");
        sv("ai-pose", data.pose_model || "Disabled");
        sv("ai-latency", data.avg_inference_ms ? data.avg_inference_ms + " ms" : "--");
        sv("ai-count", data.inference_count || 0);
        sv("ai-cameras", (data.tracked_cameras || []).length);

        // Emotion detector info
        const emoLoaded = data.emotion_loaded === true;
        sv("ai-emotion", emoLoaded ? "Active ✓" : "Loading...");
        if (data.emotion_info) {
            sv("ai-emo-latency", data.emotion_info.avg_inference_ms
                ? data.emotion_info.avg_inference_ms + " ms" : "--");
        }
        const metricEl = document.getElementById("metric-emotions");
        if (metricEl) {
            metricEl.textContent = emoLoaded ? "Active" : "Off";
            metricEl.style.color = emoLoaded ? "var(--success)" : "var(--text-secondary)";
        }

        // Intent engine info
        const intentLoaded = data.intent_loaded === true;
        sv("ai-intent", intentLoaded ? "Active ✓" : "Loading...");
        if (data.intent_info) {
            sv("ai-intent-tracks", data.intent_info.active_tracks || 0);
        }
        const intentMetric = document.getElementById("metric-intent");
        if (intentMetric) {
            intentMetric.textContent = intentLoaded ? "Active" : "Off";
            intentMetric.style.color = intentLoaded ? "var(--success)" : "var(--text-secondary)";
        }
    }

    /* ═══════════════════════════════════════════════════
       POLLING & INIT
       ═══════════════════════════════════════════════════ */

    async function poll() {
        await Promise.all([fetchMetrics(), pollCameraStates(), fetchDetectorInfo()]);
    }

    async function init() {
        console.log("[Survivalence] Initializing...");
        await Promise.all([fetchCameras(), fetchAlerts(), fetchMetrics()]);
        if (typeof Chart !== "undefined") await Promise.all([fetchTimeline(), fetchDistribution()]);
        await loadHeatmaps();
        connectAlerts();
        await checkVideoSources();
        await Promise.all([fetchRecordings(), fetchZones(), fetchLobbies(), fetchDetectorInfo()]);
        updateCameraFilter();

        // Wire up buttons
        const btnRefreshClips = document.getElementById("btn-refresh-clips");
        if (btnRefreshClips) btnRefreshClips.addEventListener("click", fetchRecordings);
        const btnAddZone = document.getElementById("btn-add-zone");
        if (btnAddZone) btnAddZone.addEventListener("click", showAddZoneModal);
        const btnAddLobby = document.getElementById("btn-add-lobby");
        if (btnAddLobby) btnAddLobby.addEventListener("click", showAddLobbyModal);

        // Alert filter dropdowns
        const camFilter = document.getElementById("alert-camera-filter");
        if (camFilter) camFilter.addEventListener("change", e => { S.alertFilter.camera = e.target.value; applyAlertFilter(); });
        const lobbyFilter = document.getElementById("alert-lobby-filter");
        if (lobbyFilter) lobbyFilter.addEventListener("change", e => { S.alertFilter.lobby = e.target.value; applyAlertFilter(); });
        const sevFilter = document.getElementById("alert-severity-filter");
        if (sevFilter) sevFilter.addEventListener("change", e => { S.alertFilter.severity = e.target.value; applyAlertFilter(); });

        // Alarm mute button
        const muteBtn = document.getElementById("alarm-mute-btn");
        if (muteBtn) muteBtn.addEventListener("click", () => {
            S.alarmMuted = !S.alarmMuted;
            muteBtn.innerHTML = S.alarmMuted ? "&#x1f507; Muted" : "&#x1f50a; Alarm";
            muteBtn.style.color = S.alarmMuted ? "var(--text-muted)" : "";
            toast("Alarm Sound", S.alarmMuted ? "Muted" : "Enabled", "low");
        });

        poll();
        S.pollTimer = setInterval(poll, POLL);
        // Refresh recordings and lobbies every 15s
        setInterval(fetchRecordings, 15000);
        setInterval(fetchLobbies, 30000);
        console.log("[Survivalence] Dashboard live (YOLOv8s + Pose + Alerts + Alarms + Lobbies + Recording)");
    }

    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
    else init();

    window.addEventListener("beforeunload", () => {
        S.anim = false;
        if (S.pollTimer) clearInterval(S.pollTimer);
        if (S.wsAlerts) S.wsAlerts.close();
        Object.values(S.wsStreams).forEach(ws => ws.close());
        Object.values(S.wsVideo).forEach(ws => ws.close());
    });

    window.Survivalence = { state: S, toast };
})();
