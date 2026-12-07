/* GajahMada AI — GDPACS Dashboard Controller (Non-Destructive, XSS-Safe) */
(function () {
  "use strict";

  const API_BASE = "/api/v2/gdpacs";

  function getAdminHeaders() {
    const headers = { "Content-Type": "application/json" };
    const key =
      (window.sessionStorage && window.sessionStorage.getItem("gajahmada_admin_api_key")) ||
      (window.sessionStorage && window.sessionStorage.getItem("gm_api_key")) ||
      "";
    if (key) {
      headers["X-API-Key"] = key;
    }
    return headers;
  }

  function setStatus(msg, isError) {
    const el = document.getElementById("gdpacs-status-msg");
    if (!el) return;
    el.textContent = msg || "";
    el.style.color = isError ? "#fca5a5" : "#94a3b8";
  }

  function showOneTimeSecret(secret) {
    const banner = document.getElementById("gdpacs-secret-banner");
    const val = document.getElementById("gdpacs-secret-value");
    if (!banner || !val) return;
    val.textContent = secret;
    banner.style.display = "flex";
  }

  function hideOneTimeSecret() {
    const banner = document.getElementById("gdpacs-secret-banner");
    const val = document.getElementById("gdpacs-secret-value");
    if (val) val.textContent = "";
    if (banner) banner.style.display = "none";
  }

  function clearEl(el) {
    while (el && el.firstChild) {
      el.removeChild(el.firstChild);
    }
  }

  function makeRowCard(titleText, subtitleText, actions) {
    const row = document.createElement("div");
    row.style.cssText =
      "padding:8px 10px;border:1px solid rgba(148,163,184,0.22);border-radius:6px;background:rgba(4,12,16,0.55);display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap";

    const info = document.createElement("div");
    const title = document.createElement("div");
    title.style.cssText = "font-weight:700;color:#e2e8f0";
    title.textContent = titleText;
    const sub = document.createElement("div");
    sub.style.cssText = "font-size:11px;color:#94a3b8";
    sub.textContent = subtitleText;
    info.appendChild(title);
    info.appendChild(sub);
    row.appendChild(info);

    if (actions && actions.length) {
      const btnWrap = document.createElement("div");
      btnWrap.style.cssText = "display:flex;gap:6px;flex-wrap:wrap";
      actions.forEach(function (act) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "tiny-btn";
        btn.textContent = act.label;
        if (act.danger) {
          btn.style.borderColor = "#f87171";
          btn.style.color = "#fecaca";
        }
        btn.addEventListener("click", act.onClick);
        btnWrap.appendChild(btn);
      });
      row.appendChild(btnWrap);
    }
    return row;
  }

  async function apiFetch(path, options) {
    const opts = Object.assign({ headers: getAdminHeaders() }, options || {});
    const res = await fetch(API_BASE + path, opts);
    const data = await res.json().catch(function () {
      return {};
    });
    if (!res.ok) {
      throw new Error(data.detail || "HTTP " + res.status);
    }
    return data;
  }

  async function refreshAll() {
    setStatus("Memuat status GDPACS...", false);
    try {
      const status = await apiFetch("/status");
      const setTxt = function (id, val) {
        const el = document.getElementById(id);
        if (el) el.textContent = String(val != null ? val : 0);
      };
      setTxt("gdpacs-stat-nodes", status.active_nodes || 0);
      setTxt("gdpacs-stat-models", status.active_models || 0);
      setTxt("gdpacs-stat-creds", status.active_credentials || 0);
      setTxt("gdpacs-stat-pending", status.pending_pairing_requests || 0);
    } catch (err) {
      setStatus("Gagal memuat status GDPACS: " + err.message, true);
      return;
    }

    try {
      const pending = await apiFetch("/admin/pairing/requests?state=APPROVAL_PENDING");
      renderPending(pending.requests || []);

      const statusData = await apiFetch("/credentials/status");
      renderNodes(statusData.nodes || []);
      renderModels(statusData.models || []);
      renderCredentials(statusData.credentials || []);

      const auditData = await apiFetch("/credentials/audit?limit=40");
      renderAudit(auditData.events || []);

      setStatus("GDPACS sinkron.", false);
    } catch (err) {
      setStatus("Memerlukan Admin API Key (klik 🔑 AUTH) untuk daftar lengkap: " + err.message, true);
    }
  }

  function renderPending(items) {
    const container = document.getElementById("gdpacs-pending-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Tidak ada permintaan pairing yang menunggu persetujuan.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (req) {
      const actions = [
        {
          label: "✓ APPROVE",
          onClick: async function () {
            try {
              const res = await apiFetch("/admin/pairing/approve", {
                method: "POST",
                body: JSON.stringify({ request_id: req.request_id }),
              });
              if (res.api_key) {
                showOneTimeSecret(res.api_key);
              } else if (res.credential && res.credential.api_key) {
                showOneTimeSecret(res.credential.api_key);
              }
              await refreshAll();
            } catch (e) {
              setStatus("Approve gagal: " + e.message, true);
            }
          },
        },
        {
          label: "✕ REJECT",
          danger: true,
          onClick: async function () {
            try {
              await apiFetch("/admin/pairing/reject", {
                method: "POST",
                body: JSON.stringify({ request_id: req.request_id, reason: "Rejected by operator" }),
              });
              await refreshAll();
            } catch (e) {
              setStatus("Reject gagal: " + e.message, true);
            }
          },
        },
      ];
      container.appendChild(
        makeRowCard(
          req.subject_type + ": " + req.subject_id,
          "req=" + req.request_id + " • state=" + req.state + " • role=" + (req.requested_role || "-"),
          actions
        )
      );
    });
  }

  function renderNodes(items) {
    const container = document.getElementById("gdpacs-nodes-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada node terdaftar di GDPACS.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (n) {
      const actions =
        n.state === "ACTIVE"
          ? [
              {
                label: "SUSPEND",
                danger: true,
                onClick: async function () {
                  try {
                    await apiFetch("/admin/node/suspend", {
                      method: "POST",
                      body: JSON.stringify({ target_id: n.node_id, reason: "Suspended via dashboard" }),
                    });
                    await refreshAll();
                  } catch (e) {
                    setStatus("Suspend node gagal: " + e.message, true);
                  }
                },
              },
            ]
          : [];
      container.appendChild(
        makeRowCard(
          n.node_id + " [" + n.state + "]",
          "role=" + (n.role || "worker") + " • trust=" + (n.trust_tier || "standard"),
          actions
        )
      );
    });
  }

  function renderModels(items) {
    const container = document.getElementById("gdpacs-models-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada model terdaftar di GDPACS.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (m) {
      const actions =
        m.status === "ACTIVE"
          ? [
              {
                label: "SUSPEND",
                danger: true,
                onClick: async function () {
                  try {
                    await apiFetch("/admin/model/suspend", {
                      method: "POST",
                      body: JSON.stringify({ target_id: m.model_id, reason: "Suspended via dashboard" }),
                    });
                    await refreshAll();
                  } catch (e) {
                    setStatus("Suspend model gagal: " + e.message, true);
                  }
                },
              },
            ]
          : [];
      const hashShort = m.checkpoint_sha256 ? m.checkpoint_sha256.slice(0, 12) + "..." : "-";
      container.appendChild(
        makeRowCard(
          m.model_id + " v" + (m.model_version || "1.0") + " [" + (m.status || "-") + "]",
          "tier=" + (m.deployment_tier || "-") + " • sha256=" + hashShort,
          actions
        )
      );
    });
  }

  function renderCredentials(items) {
    const container = document.getElementById("gdpacs-creds-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada API Credential aktif.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (c) {
      const actions =
        c.status === "ACTIVE"
          ? [
              {
                label: "↻ ROTATE",
                onClick: async function () {
                  try {
                    const res = await apiFetch("/credentials/rotate", {
                      method: "POST",
                      body: JSON.stringify({ credential_id: c.credential_id, grace_period_sec: 300 }),
                    });
                    if (res.api_key) showOneTimeSecret(res.api_key);
                    await refreshAll();
                  } catch (e) {
                    setStatus("Rotate gagal: " + e.message, true);
                  }
                },
              },
              {
                label: "✕ REVOKE",
                danger: true,
                onClick: async function () {
                  try {
                    await apiFetch("/credentials/revoke", {
                      method: "POST",
                      body: JSON.stringify({ credential_id: c.credential_id, reason: "Revoked via dashboard" }),
                    });
                    await refreshAll();
                  } catch (e) {
                    setStatus("Revoke gagal: " + e.message, true);
                  }
                },
              },
            ]
          : [];
      container.appendChild(
        makeRowCard(
          (c.credential_prefix || c.prefix || "gm_") + " (" + c.credential_type + ") [" + c.status + "]",
          "id=" + c.credential_id + " • owner=" + c.owner_identity_type + ":" + c.owner_identity_id + " • uses=" + (c.use_count || 0),
          actions
        )
      );
    });
  }

  function renderAudit(items) {
    const container = document.getElementById("gdpacs-audit-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada catatan audit.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (log) {
      const line = document.createElement("div");
      line.style.cssText =
        "padding:6px 8px;border-left:2px solid #10b981;background:rgba(4,12,16,0.45);font-size:11px";
      line.textContent =
        "[" +
        (log.outcome || "OK") +
        "] " +
        log.event_type +
        " • actor=" +
        (log.actor_id || "-") +
        " • target=" +
        (log.target_id || "-");
      container.appendChild(line);
    });
  }

  function switchTab(tabName) {
    document.querySelectorAll(".gdpacs-panel").forEach(function (p) {
      p.style.display = p.id === "gdpacs-panel-" + tabName ? "flex" : "none";
    });
    document.querySelectorAll(".gdpacs-tab").forEach(function (b) {
      if (b.getAttribute("data-tab") === tabName) {
        b.classList.add("teal-btn");
      } else {
        b.classList.remove("teal-btn");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    const openBtn = document.getElementById("btn-gdpacs-pairing");
    const modal = document.getElementById("modal-gdpacs");
    const closeBtn = document.getElementById("btn-gdpacs-close");
    const refreshBtn = document.getElementById("btn-gdpacs-refresh");
    const genCodeBtn = document.getElementById("btn-gdpacs-gen-code");
    const copyBtn = document.getElementById("btn-gdpacs-copy-secret");
    const dismissBtn = document.getElementById("btn-gdpacs-dismiss-secret");

    if (openBtn && modal) {
      openBtn.addEventListener("click", function () {
        modal.style.display = "flex";
        refreshAll();
      });
    }
    if (closeBtn && modal) {
      closeBtn.addEventListener("click", function () {
        hideOneTimeSecret();
        modal.style.display = "none";
      });
    }
    if (refreshBtn) {
      refreshBtn.addEventListener("click", refreshAll);
    }
    if (dismissBtn) {
      dismissBtn.addEventListener("click", hideOneTimeSecret);
    }
    if (copyBtn) {
      copyBtn.addEventListener("click", function () {
        const val = document.getElementById("gdpacs-secret-value");
        if (val && val.textContent && navigator.clipboard) {
          navigator.clipboard.writeText(val.textContent);
          setStatus("Secret disalin ke clipboard.", false);
        }
      });
    }
    if (genCodeBtn) {
      genCodeBtn.addEventListener("click", async function () {
        const roleEl = document.getElementById("gdpacs-code-role");
        const ttlEl = document.getElementById("gdpacs-code-ttl");
        const outEl = document.getElementById("gdpacs-generated-code");
        try {
          const res = await apiFetch("/credentials/create", {
            method: "POST",
            body: JSON.stringify({
              credential_type: "SERVICE_API_KEY",
              owner_identity_type: "OPERATOR",
              owner_identity_id: "dashboard-operator",
              bound_resource_id: "role:" + (roleEl ? roleEl.value : "worker"),
              scopes: ["node:heartbeat", "node:discover"],
              ttl_seconds: ttlEl ? Math.max(60, parseInt(ttlEl.value, 10) || 300) : 300,
            }),
          });
          if (res.api_key) {
            showOneTimeSecret(res.api_key);
          }
          if (outEl) {
            outEl.textContent = "Credential ID: " + res.credential_id + " (prefix=" + res.credential_prefix + ")";
          }
          setStatus("Service credential dibuat.", false);
          await refreshAll();
        } catch (e) {
          setStatus("Gagal membuat credential: " + e.message, true);
        }
      });
    }
    document.querySelectorAll(".gdpacs-tab").forEach(function (btn) {
      btn.addEventListener("click", function () {
        switchTab(btn.getAttribute("data-tab") || "overview");
      });
    });
  });
})();
