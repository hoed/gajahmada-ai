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

  async function guneFetch(path, options) {
    const opts = Object.assign({ headers: getAdminHeaders() }, options || {});
    const res = await fetch("/api/v2/nodes" + path, opts);
    const data = await res.json().catch(function () {
      return {};
    });
    if (!res.ok) {
      const detail = typeof data.detail === "object" ? JSON.stringify(data.detail) : data.detail;
      throw new Error(detail || "HTTP " + res.status);
    }
    return data;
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

      const guneStatus = await guneFetch("/status");
      renderGuneNodes(guneStatus.nodes || []);

      const guneHist = await guneFetch("/history?limit=30");
      renderGuneHistory(guneHist.history || []);

      setStatus("GDPACS & GUNE sinkron.", false);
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

  function showGuneInspector(title, payloadObj) {
    const pre = document.getElementById("gune-detail-inspector");
    if (!pre) return;
    pre.style.display = "block";
    pre.textContent = "=== " + title + " ===\n" + JSON.stringify(payloadObj, null, 2);
  }

  function renderGuneNodes(items) {
    const container = document.getElementById("gune-nodes-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada fork/node terdaftar melalui GUNE Universal Node Enrollment.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (n) {
      const hb = n.last_heartbeat_epoch ? new Date(n.last_heartbeat_epoch * 1000).toISOString() : "never";
      const subtitle =
        "deploy=" + (n.deployment_id || "-") +
        " • env=" + (n.runtime_environment || "-") +
        " • op=" + (n.operator_id || "independent") +
        " • repo=" + (n.fork_repo || n.upstream_repo || "-") + " (" + (n.fork_provenance_tier || "-") + ")" +
        " • ver=" + (n.software_version || "-") + " / " + (n.gip_version || "GIP/2.0") +
        " • cred=" + (n.credential_status || "-") +
        " • health=" + (n.health_status || "-") + " (hb=" + hb + ")" +
        " • infer=" + Boolean(n.inference_available) +
        " • know=" + Boolean(n.knowledge_participation) +
        " • train=" + Boolean(n.training_eligible) +
        " • revoked=" + Boolean(n.revoked);

      const actions = [
        {
          label: "RECEIPT & DETAILS",
          onClick: function () {
            showGuneInspector("GUNE Node & Signed Receipt: " + n.node_id, {
              node_id: n.node_id,
              deployment_id: n.deployment_id,
              state: n.state,
              fork_provenance_tier: n.fork_provenance_tier,
              credential_id: n.credential_id,
              credential_status: n.credential_status,
              authorized_scopes: n.authorized_scopes,
              enrollment_receipt: n.enrollment_receipt,
            });
          },
        },
        {
          label: "CAPABILITIES",
          onClick: function () {
            showGuneInspector("Authorized Capabilities (v" + n.capability_version + "): " + n.node_id, n.authorized_capabilities);
          },
        },
      ];
      if (n.state === "ACTIVE" || n.state === "DEGRADED") {
        if (n.credential_id) {
          actions.push({
            label: "↻ ROTATE KEY",
            onClick: async function () {
              try {
                const res = await apiFetch("/credentials/rotate", {
                  method: "POST",
                  body: JSON.stringify({ credential_id: n.credential_id, grace_period_sec: 120 }),
                });
                if (res.api_key) showOneTimeSecret(res.api_key);
                await refreshAll();
              } catch (e) {
                setStatus("Rotate node credential gagal: " + e.message, true);
              }
            },
          });
        }
        actions.push({
          label: "SUSPEND",
          danger: true,
          onClick: async function () {
            try {
              await guneFetch("/suspend", {
                method: "POST",
                body: JSON.stringify({ node_id: n.node_id, reason: "Suspended via GUNE dashboard" }),
              });
              await refreshAll();
            } catch (e) {
              setStatus("Suspend GUNE node gagal: " + e.message, true);
            }
          },
        });
      }
      if (n.state !== "REVOKED") {
        actions.push({
          label: "✕ REVOKE",
          danger: true,
          onClick: async function () {
            try {
              await guneFetch("/credential/revoke", {
                method: "POST",
                body: JSON.stringify({ node_id: n.node_id, reason: "Revoked via GUNE dashboard" }),
              });
              await refreshAll();
            } catch (e) {
              setStatus("Revoke GUNE node gagal: " + e.message, true);
            }
          },
        });
      }
      container.appendChild(
        makeRowCard(
          (n.node_name || "node") + " • " + n.node_id.slice(0, 18) + "... [" + n.state + "]",
          subtitle,
          actions
        )
      );
    });
  }

  function renderGuneHistory(items) {
    const container = document.getElementById("gune-history-list");
    if (!container) return;
    clearEl(container);
    if (!items.length) {
      const empty = document.createElement("div");
      empty.style.color = "#64748b";
      empty.textContent = "Belum ada riwayat enrollment GUNE.";
      container.appendChild(empty);
      return;
    }
    items.forEach(function (ev) {
      const line = document.createElement("div");
      line.style.cssText =
        "padding:5px 8px;border-left:2px solid #38bdf8;background:rgba(4,12,16,0.45);font-size:10.5px";
      line.textContent =
        "[" + (ev.from_state || "INIT") + " → " + ev.to_state + "] " +
        "node=" + (ev.node_id ? ev.node_id.slice(0, 14) + "..." : "-") +
        " • reason=" + ev.reason +
        " • at=" + ev.created_at;
      container.appendChild(line);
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
              scopes: ["service:communicate", "service:knowledge"],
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

    const genGuneBtn = document.getElementById("btn-gune-gen-cmd");
    const copyGuneBtn = document.getElementById("btn-gune-copy-cmd");
    if (genGuneBtn) {
      genGuneBtn.addEventListener("click", function () {
        const dep = (document.getElementById("gune-wiz-deploy-id")?.value || "fork-node-01").trim();
        const repo = (document.getElementById("gune-wiz-fork-repo")?.value || "your-org/gajahmada-ai").trim();
        const rt = (document.getElementById("gune-wiz-runtime")?.value || "vercel").trim();
        const origin = window.location.origin;
        const allowLocal = window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";
        const snippet = [
          "python3 -c \"",
          "from gajahmada_ai.enrollment import FileBackedVault, VercelNodeAdapter;",
          "from gajahmada_ai.security.crypto import NodeIdentity;",
          rt === "vercel"
            ? "ident = NodeIdentity(key_path=None, allow_env_key_secret=True);"
            : "ident = NodeIdentity(key_path='./node_key.pem');",
          "adp = VercelNodeAdapter(central_url='" + origin + "', identity=ident, vault=FileBackedVault('./knowledge_store/gune_vault.json'), deployment_id='" + dep + "', fork_repo='" + repo + "', runtime_environment='" + rt + "', allow_local_central=" + (allowLocal ? "True" : "False") + ");",
          "res = adp.enroll_or_resume();",
          "print('STATE:', res['state'], 'NODE_ID:', adp.identity.node_id, 'CRED_ID:', adp.credential_id)\"",
        ].join(" ");
        const out = document.getElementById("gune-wiz-cmd-out");
        if (out) {
          out.textContent = snippet;
          out.style.display = "block";
        }
        if (copyGuneBtn) copyGuneBtn.style.display = "inline-block";
        setStatus("Perintah GUNE enrollment siap disalin dan dijalankan di node target.", false);
      });
    }
    if (copyGuneBtn) {
      copyGuneBtn.addEventListener("click", function () {
        const out = document.getElementById("gune-wiz-cmd-out");
        if (out && out.textContent && navigator.clipboard) {
          navigator.clipboard.writeText(out.textContent);
          setStatus("Perintah GUNE disalin ke clipboard.", false);
        }
      });
    }
  });
})();
