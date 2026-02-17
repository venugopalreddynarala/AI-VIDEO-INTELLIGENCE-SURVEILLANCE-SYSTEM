/* ============================================================
   Survivalence – Incidents Page JavaScript
   Search, filter, and display incident records
   ============================================================ */

(function () {
    "use strict";

    const API_BASE = window.location.origin;

    function $(sel, ctx = document) { return ctx.querySelector(sel); }

    function relativeTime(iso) {
        const s = Math.floor((Date.now() - new Date(iso).getTime()) / 1000);
        if (s < 60) return `${s}s ago`;
        if (s < 3600) return `${Math.floor(s / 60)}m ago`;
        if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
        return `${Math.floor(s / 86400)}d ago`;
    }

    function pct(v) { return (v * 100).toFixed(1) + "%"; }

    async function api(path) {
        try {
            const res = await fetch(`${API_BASE}${path}`);
            if (!res.ok) throw new Error(res.status);
            return await res.json();
        } catch (e) {
            console.error(`API error [${path}]:`, e);
            return null;
        }
    }

    // ── Load camera filter options ────────────────────────────
    async function loadCameraOptions() {
        const data = await api("/api/cameras");
        const select = $("#filter-camera");
        if (!data || !select) return;
        const cameras = Array.isArray(data) ? data : (data.cameras || []);
        cameras.forEach((cam) => {
            const opt = document.createElement("option");
            opt.value = cam.camera_id || cam.id;
            opt.textContent = cam.name || cam.camera_id || cam.id;
            select.appendChild(opt);
        });
    }

    // ── Search incidents ──────────────────────────────────────
    async function searchIncidents() {
        const camera = $("#filter-camera")?.value || "";
        const type = $("#filter-type")?.value || "";
        const severity = $("#filter-severity")?.value || "";
        const hours = $("#filter-time")?.value || "24";

        let url = `/api/alerts?limit=200&hours=${hours}`;
        if (camera) url += `&camera_id=${camera}`;
        if (type) url += `&event_type=${type}`;
        if (severity) url += `&severity=${severity}`;

        const data = await api(url);
        const alerts = data ? (Array.isArray(data) ? data : (data.alerts || [])) : [];
        renderResults(alerts);
    }

    // ── Render results table ──────────────────────────────────
    function renderResults(alerts) {
        const tbody = $("#incidents-body");
        if (!tbody) return;

        if (!alerts.length) {
            tbody.innerHTML = '<tr><td colspan="8" class="empty-state">No incidents found</td></tr>';
            return;
        }

        tbody.innerHTML = alerts.map((a) => {
            const eventName = (a.event_type || "unknown").replace(/_/g, " ");
            const sev = (a.severity || "low").toLowerCase();
            const time = a.created_at || a.timestamp || "";
            const status = a.status || "active";
            const duration = a.duration_seconds
                ? `${a.duration_seconds.toFixed(0)}s`
                : "--";

            return `<tr data-id="${a.id || a.alert_id || ""}">
                <td>${time ? relativeTime(time) : "--"}</td>
                <td>${a.camera_id || "?"}</td>
                <td style="text-transform:capitalize">${eventName}</td>
                <td><span class="badge badge-${sev}">${sev}</span></td>
                <td style="font-family:var(--font-mono)">${pct(a.probability || 0)}</td>
                <td>${duration}</td>
                <td><span class="badge badge-${status === "active" ? "active" : "resolved"}">${status}</span></td>
                <td>
                    <button class="btn btn-sm" onclick="viewIncident('${a.id || a.alert_id}')">View</button>
                </td>
            </tr>`;
        }).join("");
    }

    // ── View incident detail ──────────────────────────────────
    window.viewIncident = async (id) => {
        const data = await api(`/api/alerts/${id}`);
        if (!data) return;

        const modal = $("#incident-modal");
        const body = $("#modal-body");
        if (!modal || !body) return;

        body.innerHTML = `
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:.8rem; margin-bottom:1rem;">
                <div><strong>Alert ID:</strong> ${data.id || data.alert_id}</div>
                <div><strong>Type:</strong> ${(data.event_type || "").replace(/_/g, " ")}</div>
                <div><strong>Severity:</strong> <span class="badge badge-${(data.severity||"low").toLowerCase()}">${data.severity}</span></div>
                <div><strong>Confidence:</strong> ${pct(data.probability || 0)}</div>
                <div><strong>Camera:</strong> ${data.camera_id || "?"}</div>
                <div><strong>Status:</strong> ${data.status || "active"}</div>
                <div><strong>Track IDs:</strong> ${(data.track_ids || []).join(", ") || "N/A"}</div>
                <div><strong>Created:</strong> ${data.created_at || data.timestamp || "N/A"}</div>
            </div>
            <div><strong>Explanation:</strong></div>
            <p style="color:var(--text-secondary); margin-top:.3rem;">${data.explanation || "No explanation available."}</p>
            ${data.snapshot_path ? `<div style="margin-top:1rem;"><strong>Snapshot:</strong><br><img src="${data.snapshot_path}" style="max-width:100%;border-radius:8px;margin-top:.5rem;"></div>` : ""}
            <div style="margin-top:1rem; display:flex; gap:.5rem;">
                <button class="btn btn-primary btn-sm" onclick="window.Survivalence?.acknowledgeAlert?.('${data.id || data.alert_id}') || fetch('${API_BASE}/api/alerts/${data.id || data.alert_id}/acknowledge',{method:'POST'}).then(()=>closeModal())">Acknowledge</button>
                <button class="btn btn-sm" onclick="fetch('${API_BASE}/api/alerts/${data.id || data.alert_id}/resolve',{method:'POST'}).then(()=>closeModal())">Resolve</button>
                <button class="btn btn-danger btn-sm" onclick="fetch('${API_BASE}/api/alerts/${data.id || data.alert_id}/false-alarm',{method:'POST'}).then(()=>closeModal())">False Alarm</button>
            </div>`;

        modal.style.display = "flex";
    };

    // ── Init ──────────────────────────────────────────────────
    async function init() {
        await loadCameraOptions();
        await searchIncidents();

        const btn = $("#search-btn");
        if (btn) btn.addEventListener("click", searchIncidents);

        // Also search on filter change
        ["filter-camera", "filter-type", "filter-severity", "filter-time"].forEach((id) => {
            const el = document.getElementById(id);
            if (el) el.addEventListener("change", searchIncidents);
        });
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }

})();
