(() => {
  'use strict';

  const SESSION_STORAGE_KEY = 'gm_dev_session_token';
  const ADMIN_KEY_STORAGE = 'gm_admin_api_key';

  const initPath = window.location.pathname || '/developer';
  let activeTab = initPath.startsWith('/admin') ? 'admin' : 'overview';
  let activeAdminSubTab = 'overview';
  let activePaymentStatusFilter = '';
  let authMode = initPath === '/register' ? 'register' : 'login';
  let currentUser = null;
  let lastCreatedSecret = null;
  let authPublicConfig = { recaptcha_enabled: false, recaptcha_site_key: null, supabase_url: null, google_oauth_enabled: false };
  let recaptchaWidgetId = null;

  const elAuthSection = document.getElementById('dev-auth-section');
  const elAuthForm = document.getElementById('dev-auth-form');
  const elAuthTitle = document.getElementById('auth-form-title');
  const elAuthNameWrap = document.getElementById('auth-name-wrap');
  const elAuthSubmit = document.getElementById('btn-auth-submit');
  const elAuthErr = document.getElementById('auth-error-msg');
  const elToggleAuth = document.getElementById('btn-toggle-auth-mode');
  const elRuntimePill = document.getElementById('dev-runtime-pill');
  const elUserPill = document.getElementById('dev-user-pill');
  const elBtnLogout = document.getElementById('btn-dev-logout');
  const elBtnAdminKey = document.getElementById('btn-dev-admin-key');
  const elTabBtnAdmin = document.getElementById('tab-btn-admin');
  const elTabBtnMidtrans = document.getElementById('tab-btn-midtrans');
  const elTabBtnSecurity = document.getElementById('tab-btn-security');
  const elToast = document.getElementById('dev-toast');
  const elRecaptchaWrap = document.getElementById('dev-recaptcha-wrap');
  const elRecaptchaWidget = document.getElementById('dev-recaptcha-widget');
  const elBtnGoogleLogin = document.getElementById('btn-google-login');

  function loadRecaptchaWidget(siteKey) {
    if (!siteKey || !elRecaptchaWrap || !elRecaptchaWidget) return;
    elRecaptchaWrap.style.display = 'block';
    const renderWidget = () => {
      if (window.grecaptcha && typeof window.grecaptcha.render === 'function' && recaptchaWidgetId === null) {
        recaptchaWidgetId = window.grecaptcha.render(elRecaptchaWidget, {
          sitekey: siteKey,
          theme: 'dark',
        });
      }
    };
    if (window.grecaptcha && typeof window.grecaptcha.render === 'function') {
      renderWidget();
      return;
    }
    window.__gmOnRecaptchaReady = renderWidget;
    if (!document.getElementById('gm-recaptcha-script')) {
      const s = document.createElement('script');
      s.id = 'gm-recaptcha-script';
      s.src = 'https://www.google.com/recaptcha/api.js?onload=__gmOnRecaptchaReady&render=explicit';
      s.async = true;
      s.defer = true;
      document.head.appendChild(s);
    }
  }

  function esc(v) {
    return String(v ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  const escapeHtml = esc;

  function showToast(msg) {
    if (!elToast) return;
    elToast.textContent = String(msg || '');
    elToast.style.display = 'block';
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { elToast.style.display = 'none'; }, 3800);
  }

  function getSessionToken() {
    return sessionStorage.getItem(SESSION_STORAGE_KEY) || '';
  }

  function getAdminApiKey() {
    return sessionStorage.getItem(ADMIN_KEY_STORAGE) || '';
  }

  function hasAdminAccess() {
    return (currentUser && currentUser.role === 'admin') || Boolean(getAdminApiKey());
  }

  function fmtMoney(amount, currency) {
    const num = Number(amount || 0);
    const cur = currency || 'IDR';
    return `${cur} ${num.toLocaleString('id-ID')}`;
  }

  async function apiFetch(path, opts = {}) {
    const headers = Object.assign({ 'Content-Type': 'application/json' }, opts.headers || {});
    const sess = getSessionToken();
    if (sess && !headers['X-Developer-Session'] && !headers['Authorization']) {
      headers['X-Developer-Session'] = sess;
    }
    const admKey = getAdminApiKey();
    if (path.startsWith('/api/v2/admin/') && admKey && !headers['X-API-Key']) {
      headers['X-API-Key'] = admKey;
    }
    const timeoutMs = Number(opts.timeoutMs || 45000);
    const controller = (!opts.signal && typeof AbortController !== 'undefined' && timeoutMs > 0)
      ? new AbortController()
      : null;
    const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
    let res;
    try {
      res = await fetch(path, { ...opts, headers, signal: opts.signal || (controller ? controller.signal : undefined) });
    } catch (err) {
      if (err && err.name === 'AbortError') {
        throw new Error(`Request timeout (${Math.round(timeoutMs / 1000)}s): ${path}`);
      }
      throw err;
    } finally {
      if (timer) clearTimeout(timer);
    }
    let data = null;
    try { data = await res.json(); } catch { data = null; }
    if (!res.ok) {
      const errMsg = (data && data.detail && data.detail.error && data.detail.error.message)
        || (data && data.detail && typeof data.detail === 'string' ? data.detail : null)
        || `HTTP ${res.status}`;
      throw new Error(errMsg);
    }
    return data;
  }

  let midtransSnapPromise = null;
  function loadMidtransSnap(config) {
    if (window.snap && typeof window.snap.pay === 'function') return Promise.resolve();
    if (midtransSnapPromise) return midtransSnapPromise;
    const base = config.is_production
      ? 'https://app.midtrans.com/snap/snap.js'
      : 'https://app.sandbox.midtrans.com/snap/snap.js';
    const script = document.createElement('script');
    script.src = `${base}?client-key=${encodeURIComponent(config.client_key)}`;
    script.async = true;
    midtransSnapPromise = new Promise((resolve, reject) => {
      script.onload = () => {
        if (window.snap && typeof window.snap.pay === 'function') resolve();
        else {
          midtransSnapPromise = null;
          reject(new Error('Midtrans Snap gagal dimuat.'));
        }
      };
      script.onerror = () => {
        midtransSnapPromise = null;
        reject(new Error('Tidak dapat memuat halaman pembayaran Midtrans.'));
      };
    });
    document.head.appendChild(script);
    return midtransSnapPromise;
  }

  function updateHeaderState() {
    if (currentUser) {
      elUserPill.textContent = `${currentUser.display_name} (${currentUser.role.toUpperCase()})`;
      elUserPill.style.display = 'inline-flex';
      elBtnLogout.style.display = 'inline-flex';
    } else {
      elUserPill.style.display = 'none';
      elBtnLogout.style.display = 'none';
    }
    elTabBtnAdmin.style.display = hasAdminAccess() ? 'inline-flex' : 'none';
    elTabBtnMidtrans.style.display = hasAdminAccess() ? 'inline-flex' : 'none';
    if (elTabBtnSecurity) elTabBtnSecurity.style.display = hasAdminAccess() ? 'inline-flex' : 'none';
  }

  function setTab(tabName) {
    activeTab = tabName;
    document.querySelectorAll('.dev-tab').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.tab === tabName);
    });
    renderActiveTab();
  }

  async function renderActiveTab() {
    document.querySelectorAll('.dev-panel').forEach((p) => { p.style.display = 'none'; });

    const publicTabs = new Set(['models', 'docs']);
    const adminTabs = new Set(['admin', 'midtrans', 'security']);
    if (!currentUser && !publicTabs.has(activeTab) && !(adminTabs.has(activeTab) && hasAdminAccess())) {
      elAuthSection.style.display = 'block';
      return;
    }
    if (adminTabs.has(activeTab) && !hasAdminAccess()) {
      setTab('overview');
      return;
    }
    elAuthSection.style.display = 'none';

    const panel = document.getElementById(`panel-${activeTab}`);
    if (!panel) return;
    panel.style.display = 'block';

    if (activeTab === 'overview') await renderOverview(panel);
    else if (activeTab === 'usage') await renderUsage(panel);
    else if (activeTab === 'keys') await renderKeys(panel);
    else if (activeTab === 'models') await renderModels(panel);
    else if (activeTab === 'playground') await renderPlayground(panel);
    else if (activeTab === 'billing') await renderBilling(panel);
    else if (activeTab === 'docs') renderDocs(panel);
    else if (activeTab === 'admin') await renderAdmin(panel);
    else if (activeTab === 'midtrans') await renderMidtransSettings(panel);
    else if (activeTab === 'security') await renderSecurityCenter(panel);
  }

  async function renderOverview(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat metrik aktual dari database...</div>';
    try {
      const ov = await apiFetch('/api/v2/developer/overview');
      const u = ov.usage || {};
      const mq = u.monthly_quota || {};
      const b = ov.billing || {};
      const sub = b.subscription || {};
      const svc = ov.api_service_status || {};
      const hist = Array.isArray(u.history) ? u.history : [];

      panel.innerHTML = `
        <div class="dev-grid">
          <div class="dev-card"><h3>Total API Requests</h3><div class="dev-kpi">${esc(u.total_requests ?? 0)}</div><div class="dev-sub">Sukses: ${esc(u.succeeded_requests ?? 0)} · Gagal: ${esc(u.failed_requests ?? 0)}</div></div>
          <div class="dev-card"><h3>Total Tokens Used</h3><div class="dev-kpi">${Number(u.total_tokens || 0).toLocaleString('id-ID')}</div><div class="dev-sub">In: ${Number(u.input_tokens || 0).toLocaleString('id-ID')} · Out: ${Number(u.output_tokens || 0).toLocaleString('id-ID')}</div></div>
          <div class="dev-card"><h3>Active API Keys</h3><div class="dev-kpi">${esc(ov.active_api_keys ?? 0)}</div><div class="dev-sub">Total kunci: ${esc(ov.total_api_keys ?? 0)}</div></div>
          <div class="dev-card"><h3>Current Subscription</h3><div class="dev-kpi">${esc(sub.plan_code || 'FREE')}</div><div class="dev-sub">Status: ${esc(sub.status || 'ACTIVE')} · RPM: ${esc(sub.rpm_limit || 10)}/mnt</div></div>
          <div class="dev-card"><h3>Available Quota</h3><div class="dev-kpi">${Number(mq.tokens_remaining || 0).toLocaleString('id-ID')} tok</div><div class="dev-sub">Sisa request: ${Number(mq.requests_remaining || 0).toLocaleString('id-ID')} / ${Number(mq.request_quota || 0).toLocaleString('id-ID')}</div></div>
          <div class="dev-card"><h3>Estimated Spending</h3><div class="dev-kpi">${esc(fmtMoney(u.estimated_spending_minor, b.currency))}</div><div class="dev-sub">Saldo akun: ${esc(fmtMoney(b.balance_minor, b.currency))}</div></div>
          <div class="dev-card"><h3>API Service Status</h3><div class="dev-kpi">${svc.inference_ready ? '<span class="dev-badge b-ok">INFERENCE READY</span>' : '<span class="dev-badge b-warn">RUNTIME OFFLINE</span>'}</div><div class="dev-sub">Gateway: ${esc(svc.gateway_status)} · DB: ${esc(svc.storage?.backend_type || '-')}</div></div>
        </div>
        <div class="dev-card">
          <h3>Usage History (Aktual)</h3>
          ${hist.length === 0 ? '<div class="dev-sub">Belum ada permintaan API tercatat.</div>' : `
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Waktu</th><th>Request ID</th><th>Model</th><th>Status</th><th>Tokens</th><th>Mode</th><th>Latency</th><th>Billing</th></tr></thead>
              <tbody>
                ${hist.map((h) => `
                  <tr>
                    <td>${esc(String(h.created_at || '').slice(0, 19).replace('T', ' '))}</td>
                    <td><code>${esc(h.request_id)}</code></td>
                    <td>${esc(h.model_id)}</td>
                    <td><span class="dev-badge ${h.status === 'SUCCEEDED' ? 'b-ok' : 'b-err'}">${esc(h.status)}</span></td>
                    <td>${esc(h.total_tokens)} (${esc(h.input_tokens)}/${esc(h.output_tokens)})</td>
                    <td>${esc(h.metering_mode)}</td>
                    <td>${esc(h.latency_ms)} ms</td>
                    <td>${esc(h.billing_status)}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>`}
        </div>
      `;
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function renderUsage(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat detail penggunaan API...</div>';
    try {
      const [usage, billing] = await Promise.all([
        apiFetch('/api/v2/developer/usage?limit=100'),
        apiFetch('/api/v2/developer/billing'),
      ]);
      const quota = usage.monthly_quota || {};
      const history = usage.history || [];
      const byModel = usage.by_model || [];
      panel.innerHTML = `
        <div class="dev-grid">
          <div class="dev-card"><h3>Total Request</h3><div class="dev-kpi">${Number(usage.total_requests || 0).toLocaleString('id-ID')}</div><div class="dev-sub">Berhasil: ${Number(usage.succeeded_requests || 0).toLocaleString('id-ID')} · Gagal: ${Number(usage.failed_requests || 0).toLocaleString('id-ID')}</div></div>
          <div class="dev-card"><h3>Total Token</h3><div class="dev-kpi">${Number(usage.total_tokens || 0).toLocaleString('id-ID')}</div><div class="dev-sub">Input: ${Number(usage.input_tokens || 0).toLocaleString('id-ID')} · Output: ${Number(usage.output_tokens || 0).toLocaleString('id-ID')}</div></div>
          <div class="dev-card"><h3>Biaya Usage</h3><div class="dev-kpi">${esc(fmtMoney(usage.estimated_spending_minor, usage.currency))}</div><div class="dev-sub">Saldo wallet: ${esc(fmtMoney(billing.balance_minor, billing.currency))}</div></div>
          <div class="dev-card"><h3>Kuota Paket ${esc(quota.plan_code || 'FREE')}</h3><div class="dev-kpi">${Number(quota.tokens_remaining || 0).toLocaleString('id-ID')} token tersisa</div><div class="dev-sub">${Number(quota.requests_remaining || 0).toLocaleString('id-ID')} request tersisa dari ${Number(quota.request_quota || 0).toLocaleString('id-ID')}</div></div>
        </div>
        <div class="dev-card" style="margin-bottom:14px">
          <h3>Penggunaan per Model</h3>
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Model</th><th>Request</th><th>Token</th><th>Biaya</th></tr></thead>
              <tbody>${byModel.map((m) => `<tr><td><code>${esc(m.model_id)}</code></td><td>${Number(m.requests || 0).toLocaleString('id-ID')}</td><td>${Number(m.tokens || 0).toLocaleString('id-ID')}</td><td>${esc(fmtMoney(m.cost_minor, usage.currency))}</td></tr>`).join('') || '<tr><td colspan="4">Belum ada penggunaan.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
        <div class="dev-card">
          <div class="dev-row" style="justify-content:space-between;margin-bottom:8px">
            <h3 style="margin:0">Riwayat Request (100 terakhir)</h3>
            <button class="dev-btn" id="btn-usage-billing" type="button">Lihat Billing / Top-up</button>
          </div>
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Waktu</th><th>Request ID</th><th>API Key ID</th><th>Model</th><th>Status</th><th>Input</th><th>Output</th><th>Billing</th><th>Biaya</th></tr></thead>
              <tbody>${history.map((h) => `
                <tr>
                  <td>${esc(String(h.created_at || '').slice(0, 19).replace('T', ' '))}</td>
                  <td><code>${esc(h.request_id || '-')}</code></td>
                  <td><code>${esc(h.key_id || 'playground')}</code></td>
                  <td><code>${esc(h.model_id || '-')}</code></td>
                  <td><span class="dev-badge ${h.status === 'SUCCEEDED' ? 'b-ok' : 'b-err'}">${esc(h.status)}</span></td>
                  <td>${Number(h.input_tokens || 0).toLocaleString('id-ID')}</td>
                  <td>${Number(h.output_tokens || 0).toLocaleString('id-ID')}</td>
                  <td>${esc(h.billing_status || '-')}</td>
                  <td>${esc(fmtMoney(h.cost_minor, h.currency || usage.currency))}</td>
                </tr>`).join('') || '<tr><td colspan="9">Belum ada request yang tercatat.</td></tr>'}</tbody>
            </table>
          </div>
        </div>
      `;
      panel.querySelector('#btn-usage-billing').onclick = () => setTab('billing');
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function renderKeys(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat daftar API Keys...</div>';
    try {
      const data = await apiFetch('/api/v2/developer/keys');
      const keys = Array.isArray(data.keys) ? data.keys : [];
      panel.innerHTML = `
        <div class="dev-secret-banner" id="dev-secret-reveal" style="${lastCreatedSecret ? 'display:block' : 'display:none'}">
          <div style="font-weight:700;color:#86efac;margin-bottom:6px">API Key Baru Berhasil Dibuat (Ditampilkan Sekali Saja)</div>
          <div class="dev-row">
            <code id="dev-secret-val" style="word-break:break-all;color:#ecfdf5;font-size:12px">${esc(lastCreatedSecret || '')}</code>
            <button class="dev-btn" id="btn-copy-secret" type="button">Copy Secret</button>
            <button class="dev-btn amber" id="btn-hide-secret" type="button">Sembunyikan</button>
          </div>
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <h3>Buat Developer API Key Baru</h3>
          <form id="form-create-key" class="dev-row" style="margin-top:8px">
            <input class="dev-input" id="new-key-name" placeholder="Nama key (mis. Production App)" required style="max-width:240px" />
            <select class="dev-select" id="new-key-env" style="max-width:140px">
              <option value="live">Production (gm_live_)</option>
              <option value="test">Testing (gm_test_)</option>
            </select>
            <input class="dev-input" id="new-key-tok-cap" type="number" min="1000" placeholder="Batas token/bln (opsional)" style="max-width:190px" />
            <input class="dev-input" id="new-key-rpm" type="number" min="1" max="600" placeholder="RPM (opsional)" style="max-width:130px" />
            <select class="dev-select" id="new-key-models" style="max-width:210px" title="Izin model khusus API Key">
              <option value="">Semua Model Paket</option>
              <option value="gnnm-bumblecore-300m">Khusus BumbleCore 300M</option>
              <option value="gnnm-bumblecore-12m">Khusus BumbleCore 12M</option>
              <option value="gnnm-bumblecore-20m">Khusus BumbleCore 20M</option>
            </select>
            <button class="dev-btn" type="submit">+ Generate API Key</button>
          </form>
          <div class="dev-sub" style="margin-top:8px">Default scope: <code>model:inference</code>, <code>model:read</code>, <code>usage:read</code>. Secret hanya disimpan sebagai hash HMAC-SHA256 di server.</div>
        </div>

        <div class="dev-card">
          <h3>Daftar API Keys</h3>
          ${keys.length === 0 ? '<div class="dev-sub">Belum ada API Key.</div>' : `
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Nama</th><th>Masked Key</th><th>Env</th><th>Status</th><th>Model</th><th>Scopes</th><th>Terakhir Dipakai</th><th>Aksi</th></tr></thead>
              <tbody>
                ${keys.map((k) => `
                  <tr>
                    <td>${esc(k.name)}</td>
                    <td><code>${esc(k.masked_key)}</code></td>
                    <td><span class="dev-badge ${k.environment === 'live' ? 'b-info' : 'b-warn'}">${esc(k.environment)}</span></td>
                    <td><span class="dev-badge ${k.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(k.status)}</span></td>
                    <td>${Array.isArray(k.allowed_models) && k.allowed_models.length ? k.allowed_models.map((m) => `<code>${esc(m)}</code>`).join(' ') : '<span class="dev-sub">Semua</span>'}</td>
                    <td>${(k.scopes || []).map((s) => `<code>${esc(s)}</code>`).join(' ')}</td>
                    <td>${esc(k.last_used_at ? String(k.last_used_at).slice(0, 19).replace('T', ' ') : 'Belum pernah')}</td>
                    <td>
                      ${k.status === 'ACTIVE' ? `
                        <button class="dev-btn amber btn-rotate-key" data-kid="${esc(k.key_id)}">Rotate</button>
                        <button class="dev-btn danger btn-revoke-key" data-kid="${esc(k.key_id)}">Revoke</button>
                      ` : '<span class="dev-sub">—</span>'}
                    </td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>`}
        </div>
      `;

      const btnCopy = document.getElementById('btn-copy-secret');
      if (btnCopy) btnCopy.onclick = () => {
        if (lastCreatedSecret && navigator.clipboard) {
          navigator.clipboard.writeText(lastCreatedSecret);
          showToast('API Key disalin ke clipboard.');
        }
      };
      const btnHide = document.getElementById('btn-hide-secret');
      if (btnHide) btnHide.onclick = () => {
        lastCreatedSecret = null;
        renderKeys(panel);
      };

      const form = document.getElementById('form-create-key');
      if (form) form.onsubmit = async (ev) => {
        ev.preventDefault();
        try {
          const payload = {
            name: document.getElementById('new-key-name').value.trim(),
            environment: document.getElementById('new-key-env').value,
            scopes: ['model:inference', 'model:read', 'usage:read', 'billing:read'],
          };
          const cap = document.getElementById('new-key-tok-cap').value;
          const rpm = document.getElementById('new-key-rpm').value;
          const mod = document.getElementById('new-key-models')?.value;
          if (cap) payload.monthly_token_limit = Number(cap);
          if (rpm) payload.rpm_limit = Number(rpm);
          if (mod) payload.allowed_models = [mod];
          const created = await apiFetch('/api/v2/developer/keys', { method: 'POST', body: JSON.stringify(payload) });
          lastCreatedSecret = created.api_key;
          showToast('API Key dibuat. Simpan sekarang karena tidak ditampilkan lagi.');
          renderKeys(panel);
        } catch (err) {
          showToast(err.message);
        }
      };

      panel.querySelectorAll('.btn-rotate-key').forEach((b) => {
        b.onclick = async () => {
          try {
            const res = await apiFetch(`/api/v2/developer/keys/${encodeURIComponent(b.dataset.kid)}/rotate`, { method: 'POST', body: '{}' });
            lastCreatedSecret = res.api_key;
            showToast('API Key berhasil dirotasi.');
            renderKeys(panel);
          } catch (err) { showToast(err.message); }
        };
      });
      panel.querySelectorAll('.btn-revoke-key').forEach((b) => {
        b.onclick = async () => {
          try {
            await apiFetch(`/api/v2/developer/keys/${encodeURIComponent(b.dataset.kid)}/revoke`, { method: 'POST', body: JSON.stringify({ reason: 'revoked_in_portal' }) });
            showToast('API Key dicabut.');
            renderKeys(panel);
          } catch (err) { showToast(err.message); }
        };
      });
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function renderModels(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat katalog model & status inference runtime...</div>';
    try {
      const data = await apiFetch('/api/v2/developer/models');
      const models = Array.isArray(data.models) ? data.models : [];
      panel.innerHTML = `
        <div class="dev-grid">
          ${models.map((m) => `
            <div class="dev-card">
              <div class="dev-row" style="justify-content:space-between">
                <h3 style="margin:0">${esc(m.display_name)}</h3>
                <span class="dev-badge ${m.api_available ? 'b-ok' : 'b-warn'}">${esc(m.availability_status)}</span>
              </div>
              <div class="dev-sub" style="margin:8px 0">Model ID: <code>${esc(m.model_id)}</code> · Family: ${esc(m.family)}</div>
              <div class="dev-sub">Context Length: <b>${esc(m.context_length)}</b> · Max Output: <b>${esc(m.max_output_tokens)}</b></div>
              ${m.hf_repo ? `<div class="dev-sub">HF Repo: <code>${esc(m.hf_repo)}</code>${m.metadata?.parameters ? ` · Params: ${Number(m.metadata.parameters).toLocaleString('id-ID')}` : ''}${m.metadata?.training_tokens ? ` · Tokens: ${Math.round(Number(m.metadata.training_tokens) / 1000000)}M` : ''}</div>` : ''}
              <div class="dev-sub">Input/Output: ${esc((m.input_modalities || []).join(', '))} → ${esc((m.output_modalities || []).join(', '))} · Streaming: ${m.supports_streaming ? 'Ya' : 'Tidak'}</div>
              <div class="dev-sub" style="margin-top:6px">Tarif PAYG: Input ${esc(fmtMoney(m.pricing?.input_per_1k_tokens_minor, m.pricing?.currency))}/1K · Output ${esc(fmtMoney(m.pricing?.output_per_1k_tokens_minor, m.pricing?.currency))}/1K</div>
              <div class="dev-sub" style="margin-top:6px"><a href="${esc(m.documentation_url || '/documentation')}" style="color:var(--cyan)">Lihat Dokumentasi Model →</a></div>
            </div>
          `).join('')}
        </div>
      `;
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function renderPlayground(panel) {
    const modelsData = await apiFetch('/api/v2/developer/models').catch(() => ({ models: [] }));
    const models = modelsData.models || [];
    panel.innerHTML = `
      <div class="dev-card">
        <h3>BumbleCore API Playground (Session-Authenticated)</h3>
        <div class="dev-sub" style="margin-bottom:10px">Mengirim permintaan melalui sesi akun Anda tanpa mengekspos API Key di URL atau browser logs.</div>
        <div class="dev-row" style="margin-bottom:10px">
          <select class="dev-select" id="pg-model" style="max-width:300px">
            ${models.map((m) => `<option value="${esc(m.model_id)}">${esc(m.display_name)} (${esc(m.availability_status)})</option>`).join('')}
          </select>
          <input class="dev-input" id="pg-max-tokens" type="number" value="256" min="16" max="2048" style="max-width:130px" title="max_tokens" />
          <input class="dev-input" id="pg-temp" type="number" value="0.7" min="0" max="2" step="0.1" style="max-width:110px" title="temperature" />
          <button class="dev-btn" id="btn-pg-send" type="button">▶ Kirim Prompt</button>
        </div>
        <div id="pg-model-hint" class="dev-sub" style="margin-bottom:8px"></div>
        <textarea class="dev-textarea" id="pg-prompt" placeholder="Jelaskan apa itu kecerdasan buatan."></textarea>
        <div id="pg-meta" class="dev-sub" style="margin-top:10px"></div>
        <pre class="dev-code" id="pg-output" style="margin-top:8px;min-height:110px">Respons model akan tampil di sini.</pre>
      </div>
    `;
    const pgModelSel = document.getElementById('pg-model');
    const pgMaxTok = document.getElementById('pg-max-tokens');
    const pgHint = document.getElementById('pg-model-hint');
    const syncPgBounds = () => {
      const sel = models.find((m) => m.model_id === pgModelSel.value);
      if (!sel) return;
      const cap = Number(sel.max_output_tokens || 256);
      pgMaxTok.max = String(cap);
      if (Number(pgMaxTok.value || 0) > cap) pgMaxTok.value = String(cap);
      pgHint.textContent = sel.api_available
        ? `Model ${sel.model_id} siap · Context ${sel.context_length} · Maks output ${cap} token.`
        : `Model ${sel.model_id} berstatus ${sel.availability_status} (node inference belum aktif/dikonfigurasi).`;
    };
    pgModelSel.onchange = syncPgBounds;
    syncPgBounds();
    document.getElementById('btn-pg-send').onclick = async () => {
      const prompt = document.getElementById('pg-prompt').value.trim();
      if (!prompt) return;
      const outEl = document.getElementById('pg-output');
      const metaEl = document.getElementById('pg-meta');
      outEl.textContent = 'Menghubungi BumbleCore inference runtime...';
      metaEl.textContent = '';
      try {
        const res = await apiFetch('/api/v2/developer/playground/completions', {
          method: 'POST',
          body: JSON.stringify({
            model: document.getElementById('pg-model').value,
            messages: [{ role: 'user', content: prompt }],
            max_tokens: Number(document.getElementById('pg-max-tokens').value || 256),
            temperature: Number(document.getElementById('pg-temp').value || 0.7),
          }),
        });
        outEl.textContent = res.choices?.[0]?.message?.content || JSON.stringify(res, null, 2);
        const u = res.usage || {};
        const gm = res.gajahmada || {};
        metaEl.textContent = `Request ID: ${gm.request_id || '-'} · Latency: ${gm.latency_ms || 0} ms · Tokens: ${u.total_tokens || 0} (${u.metering_mode || '-'}) · Billing: ${gm.billing_status || '-'}`;
      } catch (err) {
        outEl.textContent = `Error: ${err.message}`;
      }
    };
  }

  async function renderBilling(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat informasi langganan, paket, & transaksi...</div>';
    try {
      const [bill, plansRes, paymentConfigRes] = await Promise.all([
        apiFetch('/api/v2/developer/billing'),
        apiFetch('/api/v2/developer/plans'),
        apiFetch('/api/v2/developer/payments/config'),
      ]);
      const plans = plansRes.plans || [];
      const midtrans = paymentConfigRes.midtrans || {};
      const sub = bill.subscription || {};
      const txs = bill.transactions || [];
      const invs = bill.invoices || [];

      panel.innerHTML = `
        <div class="dev-grid">
          <div class="dev-card"><h3>Saldo Akun</h3><div class="dev-kpi">${esc(fmtMoney(bill.balance_minor, bill.currency))}</div><div class="dev-sub">Digunakan untuk Pay-As-You-Go & aktivasi paket</div></div>
          <div class="dev-card"><h3>Paket Aktif</h3><div class="dev-kpi">${esc(sub.plan_code || 'FREE')}</div><div class="dev-sub">${esc(sub.plan_name || '')} · Sisa ${Number(sub.remaining_tokens || 0).toLocaleString('id-ID')} token</div></div>
          <div class="dev-card"><h3>Total Biaya Penggunaan</h3><div class="dev-kpi">${esc(fmtMoney(bill.total_usage_charges_minor, bill.currency))}</div><div class="dev-sub">Dihitung dari ledger metering aktual</div></div>
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <h3>Top-up Saldo via Midtrans</h3>
          ${midtrans.enabled ? `
            <form id="dev-topup-form" class="dev-row" style="margin-top:10px">
              <label class="dev-sub" for="dev-topup-amount">Nominal (IDR)</label>
              <input class="dev-input" id="dev-topup-amount" type="number" min="${Number(midtrans.min_amount_minor)}" max="${Number(midtrans.max_amount_minor)}" step="1000" value="${Number(midtrans.min_amount_minor)}" required style="max-width:220px" />
              <button class="dev-btn" id="btn-dev-topup" type="submit">LANJUTKAN PEMBAYARAN</button>
            </form>
            <div class="dev-sub" style="margin-top:8px">Minimum IDR ${Number(midtrans.min_amount_minor).toLocaleString('id-ID')} · Maksimum IDR ${Number(midtrans.max_amount_minor).toLocaleString('id-ID')}. Saldo ditambahkan setelah notifikasi pembayaran server-side terverifikasi.</div>
          ` : '<div class="dev-sub">Pembayaran Midtrans belum dikonfigurasi. Admin perlu mengatur Server Key dan Client Key di environment server.</div>'}
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <h3>Paket Tersedia (Dikonfigurasi Admin)</h3>
          <div class="dev-grid" style="margin-top:10px">
            ${plans.map((p) => `
              <div class="dev-card">
                <div class="dev-row" style="justify-content:space-between">
                  <h3 style="margin:0">${esc(p.name)} (${esc(p.plan_code)})</h3>
                  ${sub.plan_code === p.plan_code ? '<span class="dev-badge b-ok">AKTIF</span>' : ''}
                </div>
                <div class="dev-kpi" style="margin:6px 0">${p.plan_code === 'ENTERPRISE' && p.price_minor === 0 ? 'Custom' : esc(fmtMoney(p.price_minor, p.currency))}</div>
                <div class="dev-sub">${esc(p.description)}</div>
                <div class="dev-sub" style="margin-top:6px">Kuota: ${Number(p.monthly_token_quota).toLocaleString('id-ID')} token · ${Number(p.monthly_request_quota).toLocaleString('id-ID')} req/bln · ${esc(p.rpm_limit)} RPM</div>
                <div class="dev-sub">PAYG: ${p.payg_enabled ? 'Aktif' : 'Tidak'} · Maks Keys: ${esc(p.max_api_keys)}</div>
              </div>
            `).join('')}
          </div>
          <div class="dev-sub">Aktivasi paket berbayar atau top-up dilakukan melalui payment gateway terverifikasi webhook server-side atau aktivasi manual oleh Administrator.</div>
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <h3>Riwayat Transaksi</h3>
          ${txs.length === 0 ? '<div class="dev-sub">Belum ada transaksi.</div>' : `
            <table class="dev-table">
              <thead><tr><th>Waktu</th><th>Ref</th><th>Jenis</th><th>Nominal</th><th>Saldo Akhir</th><th>Keterangan</th></tr></thead>
              <tbody>${txs.map((t) => `<tr><td>${esc(String(t.created_at).slice(0, 19).replace('T', ' '))}</td><td><code>${esc(t.reference)}</code></td><td>${esc(t.tx_type)}</td><td>${esc(fmtMoney(t.amount_minor, t.currency))}</td><td>${esc(fmtMoney(t.balance_after_minor, t.currency))}</td><td>${esc(t.description)}</td></tr>`).join('')}</tbody>
            </table>
          `}
        </div>

        <div class="dev-card">
          <h3>Riwayat Invoice</h3>
          ${invs.length === 0 ? '<div class="dev-sub">Belum ada invoice.</div>' : `
            <table class="dev-table">
              <thead><tr><th>Nomor</th><th>Total</th><th>Status</th><th>Periode</th></tr></thead>
              <tbody>${invs.map((i) => `<tr><td><code>${esc(i.invoice_number)}</code></td><td>${esc(fmtMoney(i.total_minor, i.currency))}</td><td><span class="dev-badge b-info">${esc(i.status)}</span></td><td>${esc(String(i.period_start).slice(0, 10))} – ${esc(String(i.period_end).slice(0, 10))}</td></tr>`).join('')}</tbody>
            </table>
          `}
        </div>
      `;

      const topupForm = panel.querySelector('#dev-topup-form');
      if (topupForm) {
        topupForm.addEventListener('submit', async (event) => {
          event.preventDefault();
          const button = panel.querySelector('#btn-dev-topup');
          const amount = Number(panel.querySelector('#dev-topup-amount').value);
          button.disabled = true;
          let snapLaunched = false;
          try {
            const checkout = await apiFetch('/api/v2/developer/payments/topup', {
              method: 'POST',
              body: JSON.stringify({ amount_minor: amount }),
            });
            await loadMidtransSnap(midtrans);
            const watchStatus = () => {
              void refreshTopupStatus(panel, checkout.order_id).finally(() => { button.disabled = false; });
            };
            window.snap.pay(checkout.snap_token, {
              onSuccess: watchStatus,
              onPending: () => {
                showToast('Pembayaran menunggu konfirmasi Midtrans.');
                watchStatus();
              },
              onError: () => {
                showToast('Pembayaran belum berhasil. Periksa status transaksi sebelum mencoba lagi.');
                watchStatus();
              },
              onClose: watchStatus,
            });
            snapLaunched = true;
          } catch (err) {
            showToast(err.message);
          } finally {
            if (!snapLaunched) button.disabled = false;
          }
        });
      }
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function refreshTopupStatus(panel, orderId) {
    let order = null;
    try {
      for (let attempt = 0; attempt < 8; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        order = await apiFetch(`/api/v2/developer/payments/orders/${encodeURIComponent(orderId)}`);
        if (order.status !== 'PENDING' && order.status !== 'CREATING') break;
      }
      await renderBilling(panel);
      if (order && order.status === 'PAID') showToast('Pembayaran terverifikasi; saldo berhasil ditambahkan.');
      else if (order && ['FAILED', 'EXPIRED'].includes(order.status)) showToast(`Pembayaran berstatus ${order.status}. Saldo tidak berubah.`);
      else if (order && ['REVERSED', 'REFUNDED'].includes(order.status)) showToast('Pembayaran dibatalkan atau dikembalikan; saldo telah disesuaikan.');
      else if (order && order.status === 'REVIEW_REQUIRED') showToast('Perubahan status pembayaran perlu ditinjau. Hubungi admin bila saldo belum sesuai.');
      else showToast('Status pembayaran masih diproses Midtrans. Saldo akan diperbarui setelah notifikasi diterima.');
    } catch (err) {
      showToast(`Status pembayaran belum dapat diperiksa: ${err.message}`);
    }
  }

  function renderDocs(panel) {
    const origin = window.location.origin;
    panel.innerHTML = `
      <div class="dev-card" style="margin-bottom:14px">
        <h3>GajahMada BumbleCore Hosted API Quickstart</h3>
        <div class="dev-sub">Endpoint OpenAI-compatible menggunakan Developer API Key (<code>Authorization: Bearer gm_live_...</code>). Model ID tersedia: <code>gnnm-bumblecore-300m</code>, <code>gnnm-bumblecore-12m</code>, <code>gnnm-bumblecore-20m</code>.</div>
        <h3 style="margin-top:14px">cURL</h3>
        <pre class="dev-code">${esc(`curl -X POST ${origin}/v1/chat/completions \\
  -H "Authorization: Bearer gm_live_YOUR_API_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "gnnm-bumblecore-300m",
    "messages": [{"role": "user", "content": "Jelaskan apa itu kecerdasan buatan."}],
    "stream": false
  }'`)}</pre>
        <h3 style="margin-top:14px">Python</h3>
        <pre class="dev-code">${esc(`import httpx

resp = httpx.post(
    "${origin}/v1/chat/completions",
    headers={"Authorization": "Bearer gm_live_YOUR_API_KEY"},
    json={
        "model": "gnnm-bumblecore-300m",
        "messages": [{"role": "user", "content": "Jelaskan apa itu kecerdasan buatan."}],
        "max_tokens": 256,
        "stream": False,
    },
    timeout=30.0,
)
print(resp.json())`)}</pre>
        <h3 style="margin-top:14px">JavaScript (Fetch)</h3>
        <pre class="dev-code">${esc(`const res = await fetch("${origin}/v1/chat/completions", {
  method: "POST",
  headers: {
    "Authorization": "Bearer gm_live_YOUR_API_KEY",
    "Content-Type": "application/json",
  },
  body: JSON.stringify({
    model: "gnnm-bumblecore-300m",
    messages: [{ role: "user", content: "Jelaskan apa itu kecerdasan buatan." }],
    stream: false,
  }),
});
console.log(await res.json());`)}</pre>
      </div>
    `;
  }

  async function renderAdmin(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat Admin Global Model Intelligence &amp; Console...</div>';
    try {
      const paymentStatusQuery = activePaymentStatusFilter
        ? `&status=${encodeURIComponent(activePaymentStatusFilter)}`
        : '';
      const endpointsByTab = {
        overview: {
          govRes: '/api/v2/admin/developer/global-overview',
          depRes: '/api/v2/admin/developer/deployments',
        },
        'global-intel': {
          hfRes: '/api/v2/admin/developer/hf/models',
          gAnaRes: '/api/v2/admin/developer/analytics/global',
        },
        'hf-registry': {
          hfRes: '/api/v2/admin/developer/hf/models',
        },
        deployments: {
          depRes: '/api/v2/admin/developer/deployments',
        },
        'api-analytics': {
          gAnaRes: '/api/v2/admin/developer/analytics/global',
        },
        customers: {
          gAnaRes: '/api/v2/admin/developer/analytics/global',
          usersRes: '/api/v2/admin/developer/users',
          keysRes: '/api/v2/admin/developer/keys',
        },
        revenue: {
          gAnaRes: '/api/v2/admin/developer/analytics/global',
          plansRes: '/api/v2/admin/developer/plans',
        },
        logs: {
          syncRes: '/api/v2/admin/developer/hf/sync-logs?limit=40',
          auditRes: '/api/v2/admin/developer/audit-logs?limit=40',
        },
        payments: {
          paymentOrdersRes: `/api/v2/admin/developer/payments/orders?limit=100${paymentStatusQuery}`,
        },
        'training-orch': {
          orchRes: '/api/v2/admin/training/overview',
          pqcRes: '/api/v2/gdpacs/status',
        },
      };
      const endpointMap = endpointsByTab[activeAdminSubTab] || endpointsByTab.overview;
      const entries = Object.entries(endpointMap);
      const responses = await Promise.all(entries.map(([, endpoint]) => apiFetch(endpoint)));
      const data = Object.fromEntries(entries.map(([key], index) => [key, responses[index]]));

      const govRes = data.govRes || {};
      const hfRes = data.hfRes || {};
      const depRes = data.depRes || {};
      const gAnaRes = data.gAnaRes || {};
      const usersRes = data.usersRes || {};
      const keysRes = data.keysRes || {};
      const plansRes = data.plansRes || {};
      const syncRes = data.syncRes || {};
      const auditRes = data.auditRes || {};
      const paymentOrdersRes = data.paymentOrdersRes || {};
      const ov = govRes.overview || {};
      const hfOv = ov.huggingface || {};
      const apiOv = ov.hosted_api || {};
      const adoption = hfRes.adoption || govRes.adoption || {};
      const hfModels = hfRes.models || [];
      const deployments = depRes.deployments || [];
      const a = gAnaRes.analytics || {};
      const users = usersRes.users || [];
      const keys = keysRes.keys || [];
      const plans = plansRes.plans || [];
      const syncLogs = syncRes.sync_logs || [];
      const audits = auditRes.audit_logs || [];
      const paymentOrders = paymentOrdersRes.orders || [];
      const orch = data.orchRes || {};
      const pqcStatus = (data.pqcRes && data.pqcRes.gqsa_pqc) || {};

      const adminTabs = [
        ['overview', '1. Overview'],
        ['global-intel', '2. Global Model Intelligence'],
        ['hf-registry', '3. Hugging Face Registry'],
        ['deployments', '4. Deployment Monitoring'],
        ['api-analytics', '5. Global API Analytics'],
        ['customers', '6. Customer & Developer'],
        ['revenue', '7. Revenue & Billing'],
        ['logs', '8. Sync & System Logs'],
        ['payments', '9. Pembelian Midtrans'],
        ['training-orch', '10. Training Orchestrator'],
      ];

      const maxDl = Math.max(1, ...hfModels.map((m) => Number(m.downloads || 0)));
      const maxTok = Math.max(1, ...(a.by_model || []).map((m) => Number(m.tokens || 0)));

      let bodyHtml = '';
      if (activeAdminSubTab === 'overview') {
        const topG = hfOv.top_growing_model;
        bodyHtml = `
          <div class="dev-card" style="margin-bottom:14px">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:10px">
              <h3 style="margin:0">Statistik Portofolio Hugging Face (${esc(hfOv.namespace || 'Hoedhud')})</h3>
              <div class="dev-row">
                ${hfOv.is_stale ? '<span class="dev-badge b-warn">DATA STALE</span>' : '<span class="dev-badge b-ok">SYNCED</span>'}
                <button class="dev-btn" id="btn-adm-hf-sync" type="button">🔄 Sync Hugging Face</button>
              </div>
            </div>
            <div class="dev-grid" style="margin-bottom:0">
              <div class="dev-card"><h3>Total HF Models</h3><div class="dev-kpi">${esc(hfOv.total_models ?? 0)}</div><div class="dev-sub">Public: ${esc(hfOv.public_models ?? 0)} · Private: ${esc(hfOv.private_models ?? 0)}</div></div>
              <div class="dev-card"><h3>Total Downloads (HF)</h3><div class="dev-kpi">${Number(hfOv.total_downloads || 0).toLocaleString('id-ID')}</div><div class="dev-sub">Terpisah dari API usage</div></div>
              <div class="dev-card"><h3>Total Likes (HF)</h3><div class="dev-kpi">${Number(hfOv.total_likes || 0).toLocaleString('id-ID')}</div></div>
              <div class="dev-card"><h3>Verified Deployments</h3><div class="dev-kpi">${esc(hfOv.verified_deployments ?? 0)} / ${esc(deployments.length)}</div><div class="dev-sub">Terhubung Hosted API: ${esc(hfOv.linked_hosted_models ?? 0)}</div></div>
              <div class="dev-card"><h3>Top Model</h3><div class="dev-kpi" style="font-size:15px">${esc(topG?.model_name || '-')}</div><div class="dev-sub">${topG ? `${Number(topG.downloads || 0).toLocaleString('id-ID')} dl${topG.growth_pct !== null && topG.growth_pct !== undefined ? ` (${topG.growth_pct >= 0 ? '+' : ''}${topG.growth_pct}%)` : ''}` : 'Belum ada data'}</div></div>
            </div>
          </div>

          <div class="dev-card" style="margin-bottom:14px">
            <h3>Statistik Penggunaan Hosted API Developer</h3>
            <div class="dev-grid" style="margin-bottom:0">
              <div class="dev-card"><h3>API Users</h3><div class="dev-kpi">${esc(apiOv.total_users ?? 0)}</div><div class="dev-sub">Aktif: ${esc(apiOv.active_users ?? 0)} · Keys Aktif: ${esc(apiOv.active_api_keys ?? 0)}</div></div>
              <div class="dev-card"><h3>Total API Requests</h3><div class="dev-kpi">${Number(apiOv.total_requests || 0).toLocaleString('id-ID')}</div><div class="dev-sub">Sukses: ${esc(apiOv.succeeded_requests ?? 0)} · Gagal: ${esc(apiOv.error_requests ?? 0)}</div></div>
              <div class="dev-card"><h3>Total Token Consumption</h3><div class="dev-kpi">${Number(apiOv.total_tokens || 0).toLocaleString('id-ID')}</div><div class="dev-sub">Avg Latency: ${esc(apiOv.avg_latency_ms ?? 0)} ms</div></div>
              <div class="dev-card"><h3>Total Revenue (Net)</h3><div class="dev-kpi">${esc(fmtMoney(apiOv.total_revenue_minor, 'IDR'))}</div><div class="dev-sub">Gross: ${esc(fmtMoney(apiOv.gross_revenue_minor, 'IDR'))}</div></div>
            </div>
          </div>

          <div class="dev-card">
            <h3>Independent Model Execution Matrix (12M · 20M · 300M)</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Model ID</th><th>Provider</th><th>Status</th><th>Enabled</th><th>Requests</th><th>Tokens</th><th>Latency Avg</th></tr></thead>
                <tbody>
                  ${deployments.map((d) => `
                    <tr>
                      <td><code>${esc(d.model_id)}</code></td>
                      <td>${esc(d.provider)}</td>
                      <td><span class="dev-badge ${d.status === 'HEALTHY' ? 'b-ok' : (d.status === 'DISABLED' ? 'b-err' : 'b-warn')}">${esc(d.status)}</span></td>
                      <td>${d.is_enabled ? 'Ya' : 'Tidak'}</td>
                      <td>${esc(d.metrics?.total_requests ?? 0)}</td>
                      <td>${Number(d.metrics?.total_tokens || 0).toLocaleString('id-ID')}</td>
                      <td>${esc(d.metrics?.avg_latency_ms ?? 0)} ms</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'global-intel') {
        bodyHtml = `
          <div class="dev-grid">
            <div class="dev-card">
              <h3>Adopsi Portofolio Hugging Face (Downloads per Model)</h3>
              <div class="dev-sub" style="margin-bottom:10px">${esc(adoption.note || 'Download HF tidak mencerminkan jumlah pengguna unik.')}</div>
              ${hfModels.length === 0 ? '<div class="dev-sub">Belum ada data sinkronisasi HF. Klik Sync Hugging Face terlebih dahulu.</div>' : hfModels.map((m) => `
                <div class="adm-bar-row">
                  <span class="adm-bar-lbl" title="${esc(m.repo_id)}">#${esc(m.popularity_rank)} ${esc(m.model_name)}</span>
                  <div class="adm-bar-track"><div class="adm-bar-fill" style="width:${Math.max(2, Math.round((Number(m.downloads || 0) / maxDl) * 100))}%"></div></div>
                  <span style="min-width:95px;text-align:right">${Number(m.downloads || 0).toLocaleString('id-ID')} dl</span>
                </div>
              `).join('')}
            </div>
            <div class="dev-card">
              <h3>Konsumsi Token Hosted API per Model</h3>
              <div class="dev-sub" style="margin-bottom:10px">Diukur aktual per model oleh API Gateway</div>
              ${(a.by_model || []).length === 0 ? '<div class="dev-sub">Belum ada trafik Hosted API.</div>' : (a.by_model || []).map((m) => `
                <div class="adm-bar-row">
                  <span class="adm-bar-lbl"><code>${esc(m.model_id)}</code></span>
                  <div class="adm-bar-track"><div class="adm-bar-fill amber" style="width:${Math.max(2, Math.round((Number(m.tokens || 0) / maxTok) * 100))}%"></div></div>
                  <span style="min-width:110px;text-align:right">${Number(m.tokens || 0).toLocaleString('id-ID')} tok</span>
                </div>
              `).join('')}
            </div>
          </div>
          <div class="dev-card">
            <h3>Perbandingan Popularitas &amp; Pertumbuhan Model Hugging Face</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Rank</th><th>Model</th><th>Task / Library</th><th>Downloads</th><th>Last Week</th><th>Likes</th><th>Growth</th><th>Hosted API</th></tr></thead>
                <tbody>
                  ${hfModels.map((m) => `
                    <tr>
                      <td>#${esc(m.popularity_rank)}</td>
                      <td><a href="${esc(m.repository_url)}" target="_blank" rel="noopener" style="color:var(--cyan)">${esc(m.repo_id)}</a></td>
                      <td>${esc(m.pipeline_tag || '-')} · ${esc(m.library_name || '-')}</td>
                      <td>${Number(m.downloads || 0).toLocaleString('id-ID')}</td>
                      <td>${m.downloads_last_week !== null && m.downloads_last_week !== undefined ? Number(m.downloads_last_week).toLocaleString('id-ID') : '—'}</td>
                      <td>${esc(m.likes)}</td>
                      <td>${m.growth_pct !== null && m.growth_pct !== undefined ? `${m.growth_pct >= 0 ? '+' : ''}${m.growth_pct}%` : '—'}</td>
                      <td>${m.linked_catalog_model_id ? `<code>${esc(m.linked_catalog_model_id)}</code>` : 'Belum terhubung'}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'hf-registry') {
        bodyHtml = `
          <div class="dev-card" style="margin-bottom:14px">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:10px">
              <h3 style="margin:0">Hugging Face Model Registry (${esc(hfRes.namespace || 'Hoedhud')})</h3>
              <button class="dev-btn" id="btn-adm-hf-sync" type="button">🔄 Sync Now</button>
            </div>
            <div class="dev-row" style="margin-bottom:10px">
              <input class="dev-input" id="adm-hf-search" type="text" placeholder="Cari repo / tag..." style="max-width:260px" />
              <select class="dev-select" id="adm-hf-vis" style="max-width:160px">
                <option value="">Semua Visibility</option>
                <option value="public">Public</option>
                <option value="private">Private</option>
              </select>
            </div>
            <div style="overflow-x:auto">
              <table class="dev-table" id="adm-hf-table">
                <thead><tr><th>Repo ID</th><th>Visibility</th><th>License</th><th>Files</th><th>Downloads</th><th>Likes</th><th>Last Modified</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${hfModels.map((m) => `
                    <tr data-repo="${esc(m.repo_id.toLowerCase())}" data-tags="${esc((m.tags || []).join(' ').toLowerCase())}" data-vis="${esc(m.visibility)}">
                      <td><b>${esc(m.repo_id)}</b><div class="dev-sub">${esc((m.tags || []).slice(0, 5).join(', '))}</div></td>
                      <td><span class="dev-badge ${m.visibility === 'public' ? 'b-info' : 'b-warn'}">${esc(m.visibility)}</span></td>
                      <td>${esc(m.license || '-')}</td>
                      <td>${esc((m.files || []).length)} files</td>
                      <td>${Number(m.downloads || 0).toLocaleString('id-ID')}</td>
                      <td>${esc(m.likes)}</td>
                      <td>${esc(String(m.last_modified || '-').slice(0, 19).replace('T', ' '))}</td>
                      <td>
                        <button class="dev-btn btn-adm-hf-detail" data-repo="${esc(m.repo_id)}" type="button">Detail</button>
                        <button class="dev-btn amber btn-adm-hf-link" data-repo="${esc(m.repo_id)}" data-mid="${esc(m.linked_catalog_model_id || m.model_name.toLowerCase().replace(/[^a-z0-9-]+/g, '-'))}" type="button">Hubungkan API</button>
                      </td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
          <div class="dev-card" id="adm-hf-detail-box" style="display:none"></div>
        `;
      } else if (activeAdminSubTab === 'deployments') {
        bodyHtml = `
          <div class="dev-card" style="margin-bottom:14px">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:10px">
              <h3 style="margin:0">Independent Model Execution &amp; Deployment Monitoring</h3>
              <button class="dev-btn amber" id="btn-adm-add-dep" type="button">+ Tambah / Atur Endpoint Model</button>
            </div>
            <div class="dev-sub" style="margin-bottom:10px">Setiap model (12M, 20M, 300M, dan model baru) mempunyai adapter, endpoint, credential ref, health check, dan lifecycle independen.</div>
            <div class="dev-grid">
              ${deployments.map((d) => `
                <div class="dev-card">
                  <div class="dev-row" style="justify-content:space-between">
                    <h3 style="margin:0"><code>${esc(d.model_id)}</code></h3>
                    <span class="dev-badge ${d.status === 'HEALTHY' ? 'b-ok' : (d.status === 'DISABLED' ? 'b-err' : 'b-warn')}">${esc(d.status)}</span>
                  </div>
                  <div class="dev-sub" style="margin:6px 0">Provider: <b>${esc(d.provider)}</b> · HF Repo: ${esc(d.repo_id || '-')}</div>
                  <div class="dev-sub">Endpoint: ${d.endpoint_configured ? `<code>${esc(d.endpoint_url)}</code>` : '<span style="color:#fde68a">Belum dikonfigurasi</span>'}</div>
                  <div class="dev-sub">Credential Env: <code>${esc(d.credential_env_key || '-')}</code> (${d.credential_configured ? 'Terset' : 'Kosong'})</div>
                  <div class="dev-sub" style="margin-top:6px">Health Latency: <b>${d.latest_health?.latency_ms ?? '-'} ms</b> · Error Rate: <b>${esc(d.metrics?.error_rate_pct ?? 0)}%</b></div>
                  <div class="dev-sub">Requests: ${esc(d.metrics?.total_requests ?? 0)} · Tokens: ${Number(d.metrics?.total_tokens || 0).toLocaleString('id-ID')} · Revenue: ${esc(fmtMoney(d.metrics?.revenue_minor, 'IDR'))}</div>
                  <div class="dev-sub">Last Success: ${esc(d.latest_health?.last_success_at ? String(d.latest_health.last_success_at).slice(0, 19).replace('T', ' ') : '-')}</div>
                  <div class="dev-row" style="margin-top:10px">
                    <button class="dev-btn btn-adm-dep-health" data-mid="${esc(d.model_id)}" type="button">Cek Health</button>
                    <button class="dev-btn amber btn-adm-dep-edit" data-mid="${esc(d.model_id)}" data-url="${esc(d.endpoint_url || '')}" data-prov="${esc(d.provider)}" data-cred="${esc(d.credential_env_key || '')}" data-rmid="${esc(d.remote_model_id || '')}" type="button">Atur Endpoint</button>
                    <button class="dev-btn ${d.is_enabled ? 'danger' : ''} btn-adm-dep-toggle" data-mid="${esc(d.model_id)}" data-enable="${d.is_enabled ? '0' : '1'}" data-url="${esc(d.endpoint_url || '')}" data-prov="${esc(d.provider)}" data-cred="${esc(d.credential_env_key || '')}" type="button">${d.is_enabled ? 'Nonaktifkan' : 'Aktifkan'}</button>
                  </div>
                </div>
              `).join('')}
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'api-analytics') {
        bodyHtml = `
          <div class="dev-grid">
            <div class="dev-card"><h3>Total API Requests</h3><div class="dev-kpi">${esc(a.total_requests ?? 0)}</div><div class="dev-sub">Sukses: ${esc(a.succeeded_requests ?? 0)} · Gagal: ${esc(a.error_requests ?? 0)}</div></div>
            <div class="dev-card"><h3>Active Users</h3><div class="dev-kpi">${esc(a.active_users ?? 0)} / ${esc(a.total_users ?? 0)}</div></div>
            <div class="dev-card"><h3>Total Tokens</h3><div class="dev-kpi">${Number(a.total_tokens || 0).toLocaleString('id-ID')}</div></div>
            <div class="dev-card"><h3>Avg Latency</h3><div class="dev-kpi">${esc(a.avg_latency_ms ?? 0)} ms</div></div>
          </div>
          <div class="dev-card" style="margin-bottom:14px">
            <h3>Performa &amp; Penggunaan per Model</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Model ID</th><th>Requests</th><th>Sukses</th><th>Error Rate</th><th>Total Tokens</th><th>Avg Latency</th><th>Revenue</th></tr></thead>
                <tbody>
                  ${(a.by_model || []).map((m) => `<tr><td><code>${esc(m.model_id)}</code></td><td>${esc(m.requests)}</td><td>${esc(m.succeeded_requests ?? 0)}</td><td>${esc(m.error_rate_pct ?? 0)}%</td><td>${Number(m.tokens || 0).toLocaleString('id-ID')}</td><td>${esc(m.avg_latency_ms ?? 0)} ms</td><td>${esc(fmtMoney(m.revenue_minor, 'IDR'))}</td></tr>`).join('') || '<tr><td colspan="7">Belum ada data usage.</td></tr>'}
                </tbody>
              </table>
            </div>
          </div>
          <div class="dev-card">
            <h3>Error Requests Terbaru</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Waktu</th><th>Request ID</th><th>Model</th><th>HTTP</th><th>Error Code</th><th>Latency</th></tr></thead>
                <tbody>
                  ${(a.recent_errors || []).map((e) => `<tr><td>${esc(String(e.created_at).slice(0, 19).replace('T', ' '))}</td><td><code>${esc(e.request_id)}</code></td><td><code>${esc(e.model_id)}</code></td><td>${esc(e.http_status)}</td><td><code>${esc(e.error_code || '-')}</code></td><td>${esc(e.latency_ms)} ms</td></tr>`).join('') || '<tr><td colspan="6">Tidak ada error terbaru.</td></tr>'}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'customers') {
        bodyHtml = `
          <div class="dev-card" style="margin-bottom:14px">
            <h3>Top Customers &amp; Penggunaan per Developer</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Email / Nama</th><th>Status</th><th>Requests</th><th>Tokens</th><th>Errors</th><th>Avg Latency</th><th>Usage Cost</th></tr></thead>
                <tbody>
                  ${(a.by_developer || []).map((d) => `<tr><td>${esc(d.email)}<div class="dev-sub">${esc(d.display_name)} (${esc(d.role)})</div></td><td><span class="dev-badge ${d.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(d.status)}</span></td><td>${esc(d.requests)}</td><td>${Number(d.tokens || 0).toLocaleString('id-ID')}</td><td>${esc(d.errors)}</td><td>${esc(d.avg_latency_ms)} ms</td><td>${esc(fmtMoney(d.revenue_minor, 'IDR'))}</td></tr>`).join('')}
                </tbody>
              </table>
            </div>
          </div>
          <div class="dev-card" style="margin-bottom:14px">
            <h3>Kelola Akun Developer &amp; Langganan</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Email</th><th>Role</th><th>Status</th><th>Paket</th><th>Saldo</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${users.map((u) => `
                    <tr>
                      <td>${esc(u.email)}<div class="dev-sub">${esc(u.user_id)}</div></td>
                      <td>${esc(u.role)}</td>
                      <td><span class="dev-badge ${u.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(u.status)}</span></td>
                      <td>${esc(u.subscription?.plan_code || '-')}</td>
                      <td>${esc(fmtMoney(u.balance_minor, u.currency))}</td>
                      <td>
                        <button class="dev-btn amber btn-adm-sub" data-uid="${esc(u.user_id)}">Ubah Paket</button>
                        <button class="dev-btn btn-adm-topup" data-uid="${esc(u.user_id)}">Adjust Saldo</button>
                        <button class="dev-btn danger btn-adm-toggle" data-uid="${esc(u.user_id)}" data-st="${u.status === 'ACTIVE' ? 'SUSPENDED' : 'ACTIVE'}">${u.status === 'ACTIVE' ? 'Suspend' : 'Activate'}</button>
                      </td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          </div>
          <div class="dev-card">
            <h3>API Keys Metadata (Tanpa Secret)</h3>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Key ID</th><th>User ID</th><th>Nama</th><th>Masked</th><th>Status</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${keys.map((k) => `<tr><td><code>${esc(k.key_id)}</code></td><td><code>${esc(k.user_id)}</code></td><td>${esc(k.name)}</td><td><code>${esc(k.masked_key)}</code></td><td><span class="dev-badge ${k.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(k.status)}</span></td><td>${k.status === 'ACTIVE' ? `<button class="dev-btn danger btn-adm-revkey" data-kid="${esc(k.key_id)}">Revoke</button>` : '—'}</td></tr>`).join('')}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'revenue') {
        bodyHtml = `
          <div class="dev-grid">
            <div class="dev-card"><h3>Pendapatan Bersih (Net)</h3><div class="dev-kpi">${esc(fmtMoney(a.actual_net_revenue_minor, 'IDR'))}</div></div>
            <div class="dev-card"><h3>Pendapatan Kotor (Gross)</h3><div class="dev-kpi">${esc(fmtMoney(a.actual_gross_revenue_minor, 'IDR'))}</div></div>
            <div class="dev-card"><h3>Total Top-Up</h3><div class="dev-kpi">${esc(fmtMoney(a.total_topups_minor, 'IDR'))}</div></div>
            <div class="dev-card"><h3>Total Refund</h3><div class="dev-kpi">${esc(fmtMoney(a.actual_refunds_minor, 'IDR'))}</div></div>
          </div>
          <div class="dev-card">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:8px">
              <h3 style="margin:0">Konfigurasi Paket &amp; Tarif Model (DB Live)</h3>
              <div class="dev-row">
                <button class="dev-btn" id="btn-adm-upsert-plan" type="button">+ Edit / Tambah Paket</button>
                <button class="dev-btn amber" id="btn-adm-upsert-model" type="button">+ Edit / Tambah Model</button>
              </div>
            </div>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Kode</th><th>Nama</th><th>Harga</th><th>Token/Bln</th><th>Req/Bln</th><th>RPM</th><th>Status</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${plans.map((p) => `<tr><td><code>${esc(p.plan_code)}</code></td><td>${esc(p.name)}</td><td>${esc(fmtMoney(p.price_minor, p.currency))}</td><td>${Number(p.monthly_token_quota).toLocaleString('id-ID')}</td><td>${Number(p.monthly_request_quota).toLocaleString('id-ID')}</td><td>${esc(p.rpm_limit)}</td><td>${esc(p.status)}</td><td><button class="dev-btn btn-adm-edit-plan" data-code="${esc(p.plan_code)}" data-name="${esc(p.name)}" data-price="${esc(p.price_minor)}" data-tok="${esc(p.monthly_token_quota)}" data-req="${esc(p.monthly_request_quota)}" data-rpm="${esc(p.rpm_limit)}">Edit</button></td></tr>`).join('')}
                </tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'payments') {
        bodyHtml = `
          <div class="dev-card">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:10px">
              <div>
                <h3 style="margin:0">Order &amp; Pembeli Midtrans</h3>
                <div class="dev-sub">Menampilkan ${paymentOrders.length} dari ${Number(paymentOrdersRes.total || 0).toLocaleString('id-ID')} order sesuai filter.</div>
              </div>
              <div class="dev-row">
                <select class="dev-select" id="adm-payment-status" style="max-width:190px">
                  <option value="" ${!activePaymentStatusFilter ? 'selected' : ''}>Semua status</option>
                  ${['CREATING', 'PENDING', 'PAID', 'FAILED', 'EXPIRED', 'REVERSED', 'REFUNDED', 'REVIEW_REQUIRED'].map((status) => `<option value="${status}" ${activePaymentStatusFilter === status ? 'selected' : ''}>${status}</option>`).join('')}
                </select>
                <button class="dev-btn" id="btn-adm-payments-refresh" type="button">Refresh</button>
              </div>
            </div>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Waktu</th><th>Pembeli</th><th>Order ID</th><th>Nominal</th><th>Status Order</th><th>Status Midtrans</th><th>Metode</th><th>Transaction ID</th></tr></thead>
                <tbody>${paymentOrders.map((o) => `
                  <tr>
                    <td>${esc(String(o.created_at || '').slice(0, 19).replace('T', ' '))}</td>
                    <td>${esc(o.display_name || '-')}<div class="dev-sub">${esc(o.email || '-')} · ${esc(o.user_id)}</div></td>
                    <td><code>${esc(o.order_id)}</code></td>
                    <td>${esc(fmtMoney(o.amount_minor, o.currency))}</td>
                    <td><span class="dev-badge ${o.status === 'PAID' ? 'b-ok' : (['FAILED', 'EXPIRED', 'REVERSED', 'REFUNDED'].includes(o.status) ? 'b-err' : 'b-warn')}">${esc(o.status)}</span></td>
                    <td>${esc(o.transaction_status || '-')}</td>
                    <td>${esc(o.payment_type || '-')}</td>
                    <td><code>${esc(o.provider_transaction_id || '-')}</code></td>
                  </tr>`).join('') || '<tr><td colspan="8">Belum ada order Midtrans.</td></tr>'}</tbody>
              </table>
            </div>
          </div>
        `;
      } else if (activeAdminSubTab === 'logs') {
        bodyHtml = `
          <div class="dev-card" style="margin-bottom:14px">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:8px">
              <h3 style="margin:0">Hugging Face Synchronization Logs</h3>
              <button class="dev-btn" id="btn-adm-hf-sync" type="button">🔄 Sync Now</button>
            </div>
            <div style="overflow-x:auto">
              <table class="dev-table">
                <thead><tr><th>Waktu</th><th>Namespace</th><th>Trigger</th><th>Discovered</th><th>Updated</th><th>Duration</th><th>Status</th></tr></thead>
                <tbody>
                  ${syncLogs.map((s) => `<tr><td>${esc(String(s.started_at).slice(0, 19).replace('T', ' '))}</td><td>${esc(s.namespace)}</td><td>${esc(s.trigger_type)}</td><td>${esc(s.models_discovered)}</td><td>${esc(s.models_updated)}</td><td>${esc(s.duration_ms)} ms</td><td><span class="dev-badge ${s.status === 'OK' ? 'b-ok' : 'b-err'}">${esc(s.status)}</span>${s.error_message ? `<div class="dev-sub">${esc(s.error_message)}</div>` : ''}</td></tr>`).join('') || '<tr><td colspan="7">Belum ada riwayat sinkronisasi.</td></tr>'}
                </tbody>
              </table>
            </div>
          </div>
          <div class="dev-card">
            <h3>Admin Audit Logs</h3>
            ${audits.length === 0 ? '<div class="dev-sub">Belum ada audit log.</div>' : `
              <table class="dev-table">
                <thead><tr><th>Waktu</th><th>Actor</th><th>Action</th><th>Target</th></tr></thead>
                <tbody>${audits.map((l) => `<tr><td>${esc(String(l.created_at).slice(0, 19).replace('T', ' '))}</td><td>${esc(l.actor_id)}</td><td><code>${esc(l.action)}</code></td><td>${esc(l.target_type)}:${esc(l.target_id)}</td></tr>`).join('')}</tbody>
              </table>
            `}
          </div>
        `;
      } else if (activeAdminSubTab === 'training-orch') {
        const workers = orch.workers || [];
        const jobs = orch.jobs || [];
        const pqcBadge = pqcStatus.quantum_safe_claim
          ? '<span class="dev-badge b-ok">QUANTUM-SAFE HYBRID ACTIVE</span>'
          : '<span class="dev-badge b-warn">COMPATIBILITY (ED25519 + X25519)</span>';
        bodyHtml = `
          <div class="dev-grid" style="margin-bottom:14px">
            <div class="dev-card"><h3>Compute Workers</h3><div class="dev-kpi">${esc(orch.workers_total ?? 0)}</div></div>
            <div class="dev-card"><h3>Active Leases</h3><div class="dev-kpi">${esc(orch.active_leases ?? 0)}</div></div>
            <div class="dev-card"><h3>Training Jobs</h3><div class="dev-kpi">${esc(orch.jobs_total ?? 0)}</div></div>
            <div class="dev-card"><h3>GQSA PQC Status</h3><div style="margin-top:6px">${pqcBadge}</div><div class="dev-sub">Provider: ${esc(pqcStatus.provider || 'none')}</div></div>
          </div>
          <div class="dev-grid" style="margin-bottom:14px">
            <div class="dev-card">
              <h3>Daftarkan GPU Worker</h3>
              <div class="dev-row" style="gap:8px;flex-wrap:wrap">
                <input class="dev-input" id="orch-wrk-name" placeholder="Nama worker (cth: win11-rtx4070)" style="flex:1;min-width:160px">
                <select class="dev-select" id="orch-wrk-provider">
                  <option value="local_windows">Windows 11 GPU</option>
                  <option value="colab">Google Colab</option>
                  <option value="local_linux">Linux GPU</option>
                  <option value="cloud_gpu">Cloud GPU</option>
                </select>
                <input class="dev-input" id="orch-wrk-gpu" placeholder="GPU (cth: RTX 4070)" style="width:140px">
                <input class="dev-input" id="orch-wrk-vram" type="number" step="0.1" value="12.0" style="width:90px">
                <button class="dev-btn primary" id="btn-orch-add-worker" type="button">+ Register Worker</button>
              </div>
              <pre id="orch-worker-token-out" class="dev-code" style="display:none;margin-top:10px"></pre>
            </div>
            <div class="dev-card">
              <h3>Buat Training Job</h3>
              <div class="dev-row" style="gap:8px;flex-wrap:wrap">
                <input class="dev-input" id="orch-job-profile" value="gnnm-opticore-1b" style="width:160px">
                <input class="dev-input" id="orch-job-repo" value="Hoedhud/GNNM_opticore_1b" style="flex:1;min-width:180px">
                <input class="dev-input" id="orch-job-tokens" type="number" value="50000000" style="width:120px">
                <button class="dev-btn primary" id="btn-orch-add-job" type="button">+ Queue Job</button>
              </div>
            </div>
          </div>
          <div class="dev-card" style="margin-bottom:14px">
            <div class="dev-row" style="justify-content:space-between;margin-bottom:8px">
              <h3 style="margin:0">Daftar Compute Workers</h3>
              <button class="dev-btn" id="btn-orch-refresh" type="button">↻ Refresh</button>
            </div>
            ${!workers.length ? '<div class="dev-sub">Belum ada worker terdaftar.</div>' : `
              <table class="dev-table">
                <thead><tr><th>Worker</th><th>Provider</th><th>GPU</th><th>Status</th><th>Job</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${workers.map((w) => `
                    <tr>
                      <td><strong>${esc(w.worker_name)}</strong><br><span class="dev-sub">${esc(w.worker_id)}</span></td>
                      <td>${esc(w.provider_type)}</td>
                      <td>${esc(w.gpu_name || '-')} (${esc(w.vram_gb ?? 0)} GB)</td>
                      <td><span class="dev-badge ${w.status === 'RUNNING' ? 'b-ok' : w.status === 'REVOKED' ? 'b-err' : 'b-warn'}">${esc(w.status)}</span></td>
                      <td>${esc(w.current_job_id || '-')}</td>
                      <td>${w.status !== 'REVOKED' ? `<button class="dev-btn danger btn-orch-revoke" data-wid="${esc(w.worker_id)}" type="button">Revoke</button>` : '-'}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            `}
          </div>
          <div class="dev-card">
            <h3>Daftar Training Jobs</h3>
            ${!jobs.length ? '<div class="dev-sub">Belum ada training job.</div>' : `
              <table class="dev-table">
                <thead><tr><th>Job ID</th><th>Model</th><th>Status</th><th>Step / Tokens</th><th>Fence</th><th>Best Val</th><th>Aksi</th></tr></thead>
                <tbody>
                  ${jobs.map((j) => `
                    <tr>
                      <td><code>${esc(j.job_id)}</code></td>
                      <td>${esc(j.model_profile)}<br><span class="dev-sub">${esc(j.target_repo_id)}</span></td>
                      <td><span class="dev-badge ${j.status === 'COMPLETED' ? 'b-ok' : j.status === 'CANCELLED' ? 'b-err' : 'b-warn'}">${esc(j.status)}</span></td>
                      <td>${esc(j.current_step)} / ${Number(j.tokens_seen || 0).toLocaleString('id-ID')}</td>
                      <td>#${esc(j.fencing_token)}</td>
                      <td>${j.best_val_loss !== null && j.best_val_loss !== undefined ? Number(j.best_val_loss).toFixed(4) : '-'}</td>
                      <td>${j.status !== 'CANCELLED' && j.status !== 'COMPLETED' ? `<button class="dev-btn danger btn-orch-cancel" data-jid="${esc(j.job_id)}" type="button">Cancel</button>` : '-'}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            `}
          </div>
        `;
      }

      panel.innerHTML = `
        <div class="adm-subnav" role="tablist">
          <span class="adm-only-pill">ADMIN ONLY</span>
          ${adminTabs.map(([id, label]) => `<button type="button" class="adm-subtab ${activeAdminSubTab === id ? 'active' : ''}" data-admtab="${id}">${esc(label)}</button>`).join('')}
        </div>
        ${bodyHtml}
      `;

      panel.querySelectorAll('.adm-subtab').forEach((btn) => {
        btn.onclick = () => {
          activeAdminSubTab = btn.dataset.admtab;
          renderAdmin(panel);
        };
      });

      const paymentStatusSelect = panel.querySelector('#adm-payment-status');
      if (paymentStatusSelect) {
        paymentStatusSelect.onchange = () => {
          activePaymentStatusFilter = paymentStatusSelect.value;
          renderAdmin(panel);
        };
      }
      const paymentsRefreshBtn = panel.querySelector('#btn-adm-payments-refresh');
      if (paymentsRefreshBtn) paymentsRefreshBtn.onclick = () => renderAdmin(panel);

      const orchRefreshBtn = panel.querySelector('#btn-orch-refresh');
      if (orchRefreshBtn) orchRefreshBtn.onclick = () => renderAdmin(panel);

      const orchAddWorkerBtn = panel.querySelector('#btn-orch-add-worker');
      if (orchAddWorkerBtn) {
        orchAddWorkerBtn.onclick = async () => {
          const name = (panel.querySelector('#orch-wrk-name')?.value || '').trim();
          const provider = panel.querySelector('#orch-wrk-provider')?.value || 'local_windows';
          const gpu = (panel.querySelector('#orch-wrk-gpu')?.value || '').trim();
          const vram = Number(panel.querySelector('#orch-wrk-vram')?.value || 0);
          if (!name) { showToast('Nama worker wajib diisi.'); return; }
          try {
            const res = await apiFetch('/api/v2/admin/training/workers', {
              method: 'POST',
              body: JSON.stringify({ worker_name: name, provider_type: provider, gpu_name: gpu || null, vram_gb: vram }),
            });
            const out = panel.querySelector('#orch-worker-token-out');
            if (out) {
              out.style.display = 'block';
              out.textContent = `Worker terdaftar!\n$env:GAJAHMADA_WORKER_ID = "${res.worker_id}"\n$env:GAJAHMADA_WORKER_TOKEN = "${res.worker_token}"`;
            }
            showToast(`Worker ${res.worker_id} terdaftar.`);
          } catch (err) {
            showToast(err.message);
          }
        };
      }

      const orchAddJobBtn = panel.querySelector('#btn-orch-add-job');
      if (orchAddJobBtn) {
        orchAddJobBtn.onclick = async () => {
          const profile = (panel.querySelector('#orch-job-profile')?.value || 'gnnm-opticore-1b').trim();
          const repo = (panel.querySelector('#orch-job-repo')?.value || 'Hoedhud/GNNM_opticore_1b').trim();
          const tokens = Number(panel.querySelector('#orch-job-tokens')?.value || 50000000);
          try {
            await apiFetch('/api/v2/admin/training/jobs', {
              method: 'POST',
              body: JSON.stringify({ model_profile: profile, target_repo_id: repo, target_tokens: tokens }),
            });
            showToast(`Job ${profile} ditambahkan ke antrean.`);
            renderAdmin(panel);
          } catch (err) {
            showToast(err.message);
          }
        };
      }

      panel.querySelectorAll('.btn-orch-revoke').forEach((btn) => {
        btn.onclick = async () => {
          try {
            await apiFetch(`/api/v2/admin/training/workers/${btn.dataset.wid}/revoke`, { method: 'POST', body: '{}' });
            showToast(`Worker ${btn.dataset.wid} direvoke.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });

      panel.querySelectorAll('.btn-orch-cancel').forEach((btn) => {
        btn.onclick = async () => {
          try {
            await apiFetch(`/api/v2/admin/training/jobs/${btn.dataset.jid}/cancel`, { method: 'POST', body: '{}' });
            showToast(`Job ${btn.dataset.jid} dibatalkan.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });

      const syncBtn = document.getElementById('btn-adm-hf-sync');
      if (syncBtn) {
        syncBtn.onclick = async () => {
          syncBtn.disabled = true;
          try {
            const res = await apiFetch('/api/v2/admin/developer/hf/sync', { method: 'POST', body: '{}' });
            showToast(`Sinkronisasi HF selesai: ${res.sync?.models_discovered ?? 0} model ditemukan.`);
            renderAdmin(panel);
          } catch (err) {
            showToast(err.message);
            syncBtn.disabled = false;
          }
        };
      }

      const hfSearch = document.getElementById('adm-hf-search');
      const hfVis = document.getElementById('adm-hf-vis');
      const filterHfTable = () => {
        const q = (hfSearch?.value || '').trim().toLowerCase();
        const v = (hfVis?.value || '').trim().toLowerCase();
        panel.querySelectorAll('#adm-hf-table tbody tr').forEach((tr) => {
          const okQ = !q || tr.dataset.repo.includes(q) || tr.dataset.tags.includes(q);
          const okV = !v || tr.dataset.vis === v;
          tr.style.display = (okQ && okV) ? '' : 'none';
        });
      };
      if (hfSearch) hfSearch.oninput = filterHfTable;
      if (hfVis) hfVis.onchange = filterHfTable;

      panel.querySelectorAll('.btn-adm-hf-detail').forEach((b) => {
        b.onclick = async () => {
          try {
            const res = await apiFetch(`/api/v2/admin/developer/hf/models/${encodeURIComponent(b.dataset.repo)}`);
            const m = res.model || {};
            const box = document.getElementById('adm-hf-detail-box');
            if (box) {
              box.style.display = 'block';
              box.innerHTML = `
                <h3>Detail Model: ${esc(m.repo_id)}</h3>
                <div class="dev-sub">Downloads: <b>${Number(m.downloads || 0).toLocaleString('id-ID')}</b> · Likes: <b>${esc(m.likes)}</b> · Visibility: ${esc(m.visibility)} · Snapshots: ${esc((m.snapshots || []).length)}</div>
                <div class="dev-sub" style="margin-top:6px">Files (${(m.files || []).length}): <code>${esc((m.files || []).join(', '))}</code></div>
              `;
            }
          } catch (err) { showToast(err.message); }
        };
      });

      panel.querySelectorAll('.btn-adm-hf-link').forEach((b) => {
        b.onclick = async () => {
          const mid = window.prompt('Model ID di Hosted API Catalog:', b.dataset.mid || 'gnnm-model');
          if (!mid) return;
          const ep = window.prompt('Endpoint URL Inference Node (opsional, kosongkan jika belum ada):', '');
          if (ep === null) return;
          try {
            await apiFetch('/api/v2/admin/developer/models', {
              method: 'POST',
              body: JSON.stringify({
                model_id: mid.trim().toLowerCase(),
                display_name: b.dataset.repo.split('/')[1] || mid.trim(),
                hf_repo: b.dataset.repo,
                status: 'ACTIVE',
              }),
            });
            await apiFetch('/api/v2/admin/developer/deployments', {
              method: 'POST',
              body: JSON.stringify({
                model_id: mid.trim().toLowerCase(),
                repo_id: b.dataset.repo,
                provider: ep.trim() ? 'gajahmada_hosted_api' : 'hf_published',
                endpoint_url: ep.trim() || null,
                is_enabled: true,
              }),
            });
            showToast(`Model ${mid.trim()} terhubung ke Catalog & Deployment Registry.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });

      panel.querySelectorAll('.btn-adm-dep-health').forEach((b) => {
        b.onclick = async () => {
          try {
            const res = await apiFetch(`/api/v2/admin/developer/deployments/${encodeURIComponent(b.dataset.mid)}/health-check`, { method: 'POST' });
            showToast(`Health ${b.dataset.mid}: ${res.health?.status} (${res.health?.latency_ms ?? '-'} ms)`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });

      async function promptDeployment(defaults = {}) {
        const mid = window.prompt('Model ID:', defaults.mid || 'gnnm-bumblecore-20m');
        if (!mid) return;
        const prov = window.prompt('Provider (gajahmada_hosted_api / hf_inference_endpoint / hf_inference_provider / hf_published / external_node):', defaults.prov || 'gajahmada_hosted_api');
        if (!prov) return;
        const ep = window.prompt('Endpoint URL (kosongkan untuk unconfigured):', defaults.url || '');
        if (ep === null) return;
        const cred = window.prompt('Nama Env Var Secret (mis. GAJAHMADA_INFERENCE_KEY_20M):', defaults.cred || '');
        if (cred === null) return;
        const rmid = window.prompt('Remote Model ID (opsional):', defaults.rmid || '');
        if (rmid === null) return;
        try {
          await apiFetch('/api/v2/admin/developer/deployments', {
            method: 'POST',
            body: JSON.stringify({
              model_id: mid.trim().toLowerCase(),
              provider: prov.trim(),
              endpoint_url: ep.trim() || null,
              credential_env_key: cred.trim() || null,
              remote_model_id: rmid.trim() || null,
              is_enabled: true,
            }),
          });
          showToast(`Deployment ${mid.trim()} diperbarui.`);
          renderAdmin(panel);
        } catch (err) { showToast(err.message); }
      }
      const btnAddDep = document.getElementById('btn-adm-add-dep');
      if (btnAddDep) btnAddDep.onclick = () => promptDeployment();
      panel.querySelectorAll('.btn-adm-dep-edit').forEach((b) => {
        b.onclick = () => promptDeployment({
          mid: b.dataset.mid,
          prov: b.dataset.prov,
          url: b.dataset.url,
          cred: b.dataset.cred,
          rmid: b.dataset.rmid,
        });
      });
      panel.querySelectorAll('.btn-adm-dep-toggle').forEach((b) => {
        b.onclick = async () => {
          const enable = b.dataset.enable === '1';
          try {
            await apiFetch('/api/v2/admin/developer/deployments', {
              method: 'POST',
              body: JSON.stringify({
                model_id: b.dataset.mid,
                provider: b.dataset.prov || 'gajahmada_hosted_api',
                endpoint_url: b.dataset.url || null,
                credential_env_key: b.dataset.cred || null,
                is_enabled: enable,
              }),
            });
            showToast(`Model ${b.dataset.mid} ${enable ? 'diaktifkan' : 'dinonaktifkan'}.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });

      panel.querySelectorAll('.btn-adm-toggle').forEach((b) => {
        b.onclick = async () => {
          try {
            await apiFetch(`/api/v2/admin/developer/users/${encodeURIComponent(b.dataset.uid)}`, {
              method: 'PATCH',
              body: JSON.stringify({ status: b.dataset.st }),
            });
            showToast(`Status akun diperbarui menjadi ${b.dataset.st}.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });
      panel.querySelectorAll('.btn-adm-sub').forEach((b) => {
        b.onclick = async () => {
          const plan = window.prompt('Masukkan kode paket (FREE / DEVELOPER / PRO / BUSINESS / ENTERPRISE):', 'DEVELOPER');
          if (!plan) return;
          try {
            await apiFetch('/api/v2/admin/developer/subscriptions/activate', {
              method: 'POST',
              body: JSON.stringify({ user_id: b.dataset.uid, plan_code: plan.trim().toUpperCase() }),
            });
            showToast(`Paket ${plan.toUpperCase()} diaktifkan.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });
      panel.querySelectorAll('.btn-adm-topup').forEach((b) => {
        b.onclick = async () => {
          const amt = window.prompt('Masukkan nominal adjustment saldo (positif untuk top-up, negatif untuk koreksi):', '100000');
          if (!amt) return;
          try {
            await apiFetch('/api/v2/admin/developer/billing/adjust', {
              method: 'POST',
              body: JSON.stringify({
                user_id: b.dataset.uid,
                tx_type: Number(amt) >= 0 ? 'TOPUP' : 'ADMIN_ADJUSTMENT',
                amount_minor: Number(amt),
                reference: `admin-${Date.now()}`,
                description: 'Adjustment saldo via Admin Console',
                idempotency_key: `adm-adj-${b.dataset.uid}-${Date.now()}`,
              }),
            });
            showToast('Saldo akun berhasil diperbarui.');
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });
      panel.querySelectorAll('.btn-adm-revkey').forEach((b) => {
        b.onclick = async () => {
          try {
            await apiFetch(`/api/v2/admin/developer/keys/${encodeURIComponent(b.dataset.kid)}/revoke`, {
              method: 'POST',
              body: JSON.stringify({ reason: 'revoked_by_admin_console' }),
            });
            showToast('API Key dicabut oleh Admin.');
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      });
      async function promptAndSavePlan(defaults = {}) {
        const code = window.prompt('Kode Paket (mis. FREE / DEVELOPER / PRO / BUSINESS / ENTERPRISE):', defaults.code || 'DEVELOPER');
        if (!code) return;
        const name = window.prompt('Nama Paket:', defaults.name || code);
        if (!name) return;
        const price = window.prompt('Harga per siklus (IDR):', String(defaults.price ?? 149000));
        if (price === null) return;
        const tok = window.prompt('Kuota Token Bulanan:', String(defaults.tok ?? 1000000));
        if (tok === null) return;
        const req = window.prompt('Kuota Request Bulanan:', String(defaults.req ?? 5000));
        if (req === null) return;
        const rpm = window.prompt('Rate Limit (RPM):', String(defaults.rpm ?? 30));
        if (rpm === null) return;
        try {
          await apiFetch('/api/v2/admin/developer/plans', {
            method: 'POST',
            body: JSON.stringify({
              plan_code: code.trim().toUpperCase(),
              name: name.trim(),
              price_minor: Number(price),
              monthly_token_quota: Number(tok),
              monthly_request_quota: Number(req),
              rpm_limit: Number(rpm),
            }),
          });
          showToast(`Paket ${code.trim().toUpperCase()} disimpan ke database.`);
          renderAdmin(panel);
        } catch (err) { showToast(err.message); }
      }
      const btnUpsertPlan = document.getElementById('btn-adm-upsert-plan');
      if (btnUpsertPlan) btnUpsertPlan.onclick = () => promptAndSavePlan();
      panel.querySelectorAll('.btn-adm-edit-plan').forEach((b) => {
        b.onclick = () => promptAndSavePlan({
          code: b.dataset.code,
          name: b.dataset.name,
          price: b.dataset.price,
          tok: b.dataset.tok,
          req: b.dataset.req,
          rpm: b.dataset.rpm,
        });
      });
      const btnUpsertModel = document.getElementById('btn-adm-upsert-model');
      if (btnUpsertModel) {
        btnUpsertModel.onclick = async () => {
          const mid = window.prompt('Model ID (mis. gnnm-bumblecore-300m):', 'gnnm-bumblecore-300m');
          if (!mid) return;
          const dname = window.prompt('Display Name:', mid);
          if (!dname) return;
          const ctx = window.prompt('Context Length:', '2048');
          if (ctx === null) return;
          const inP = window.prompt('Tarif Input per 1K token (IDR):', '15');
          if (inP === null) return;
          const outP = window.prompt('Tarif Output per 1K token (IDR):', '30');
          if (outP === null) return;
          try {
            await apiFetch('/api/v2/admin/developer/models', {
              method: 'POST',
              body: JSON.stringify({
                model_id: mid.trim().toLowerCase(),
                display_name: dname.trim(),
                context_length: Number(ctx),
                input_price_per_1k_minor: Number(inP),
                output_price_per_1k_minor: Number(outP),
              }),
            });
            showToast(`Model ${mid.trim()} disimpan ke katalog.`);
            renderAdmin(panel);
          } catch (err) { showToast(err.message); }
        };
      }
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  async function renderMidtransSettings(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat pengaturan Midtrans...</div>';
    try {
      const paymentConfig = await apiFetch('/api/v2/admin/developer/payments/config');
      const gatewayConfigured = Boolean(paymentConfig.enabled);
      panel.innerHTML = `
        <div class="dev-card" style="margin-bottom:14px">
          <div class="dev-row" style="justify-content:space-between;margin-bottom:10px">
            <h3 style="margin:0">Pengaturan Midtrans</h3>
            <span class="dev-badge ${gatewayConfigured ? 'b-ok' : 'b-warn'}">${gatewayConfigured ? 'SIAP' : (!paymentConfig.configured_enabled ? 'DINONAKTIFKAN ADMIN' : 'BELUM DIKONFIGURASI')}</span>
          </div>
          <div class="dev-grid">
            <div class="dev-card"><h3>Mode Aktif</h3><div class="dev-kpi">${esc((paymentConfig.mode || 'sandbox').toUpperCase())}</div></div>
            <div class="dev-card"><h3>Server Key</h3><div class="dev-kpi">${paymentConfig.server_key_configured ? 'Terkonfigurasi' : 'Belum ada'}</div><div class="dev-sub">Nilai rahasia tidak ditampilkan.</div></div>
            <div class="dev-card"><h3>Client Key</h3><div class="dev-kpi">${paymentConfig.client_key_configured ? 'Terkonfigurasi' : 'Belum ada'}</div></div>
            <div class="dev-card"><h3>Batas Top-up</h3><div class="dev-kpi" style="font-size:16px">${esc(fmtMoney(paymentConfig.min_amount_minor, 'IDR'))} – ${esc(fmtMoney(paymentConfig.max_amount_minor, 'IDR'))}</div></div>
          </div>
          <form id="adm-midtrans-settings-form" class="dev-card" style="margin-top:12px">
            <h3>Konfigurasi Gateway</h3>
            <div class="dev-row" style="margin-top:10px">
              <label class="dev-sub"><input id="adm-midtrans-enabled" type="checkbox" ${paymentConfig.configured_enabled ? 'checked' : ''} /> Aktifkan pembayaran/top-up</label>
              <label class="dev-sub" for="adm-midtrans-mode">Mode</label>
              <select class="dev-select" id="adm-midtrans-mode" style="max-width:180px">
                <option value="sandbox" ${paymentConfig.mode !== 'production' ? 'selected' : ''}>Sandbox</option>
                <option value="production" ${paymentConfig.mode === 'production' ? 'selected' : ''}>Production</option>
              </select>
              <label class="dev-sub" for="adm-midtrans-min">Minimum (IDR)</label>
              <input class="dev-input" id="adm-midtrans-min" type="number" min="1000" max="1000000000" step="1000" value="${Number(paymentConfig.min_amount_minor || 10000)}" required style="max-width:180px" />
              <label class="dev-sub" for="adm-midtrans-max">Maksimum (IDR)</label>
              <input class="dev-input" id="adm-midtrans-max" type="number" min="1000" max="1000000000" step="1000" value="${Number(paymentConfig.max_amount_minor || 10000000)}" required style="max-width:180px" />
              <button class="dev-btn" id="btn-adm-midtrans-save" type="submit">Simpan Pengaturan</button>
            </div>
          </form>
          <div class="dev-sub">Server Key dan Client Key tetap dikelola di Vercel → Project Settings → Environment Variables: <code>GAJAHMADA_MIDTRANS_SERVER_KEY</code> dan <code>GAJAHMADA_MIDTRANS_CLIENT_KEY</code>. Jangan memasukkan Server Key ke browser atau database. Perubahan key di Vercel memerlukan redeploy.</div>
          <div class="dev-sub" style="margin-top:8px">Payment Notification URL Midtrans MAP:</div>
          <pre class="dev-code">${esc(paymentConfig.notification_url || '-')}</pre>
        </div>
      `;
      const form = panel.querySelector('#adm-midtrans-settings-form');
      form.onsubmit = async (event) => {
        event.preventDefault();
        const saveButton = panel.querySelector('#btn-adm-midtrans-save');
        saveButton.disabled = true;
        try {
          await apiFetch('/api/v2/admin/developer/payments/config', {
            method: 'PUT',
            body: JSON.stringify({
              enabled: panel.querySelector('#adm-midtrans-enabled').checked,
              is_production: panel.querySelector('#adm-midtrans-mode').value === 'production',
              min_amount_minor: Number(panel.querySelector('#adm-midtrans-min').value),
              max_amount_minor: Number(panel.querySelector('#adm-midtrans-max').value),
            }),
          });
          showToast('Pengaturan Midtrans berhasil disimpan.');
          await renderMidtransSettings(panel);
        } catch (err) {
          showToast(err.message);
          saveButton.disabled = false;
        }
      };
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
    }
  }

  function applyAuthModeUI() {
    if (!elAuthTitle) return;
    elAuthTitle.textContent = authMode === 'login' ? 'Masuk ke GajahMada Developer Portal' : 'Daftar Akun GajahMada Developer';
    elAuthNameWrap.style.display = authMode === 'register' ? 'block' : 'none';
    elAuthSubmit.textContent = authMode === 'login' ? 'MASUK' : 'DAFTAR & AKTIFKAN FREE TIER';
    elToggleAuth.textContent = authMode === 'login' ? 'Daftar Akun Baru' : 'Sudah Punya Akun? Masuk';
    elAuthErr.textContent = '';
  }

  // Auth mode toggle & submit
  if (elToggleAuth) {
    elToggleAuth.onclick = () => {
      authMode = authMode === 'login' ? 'register' : 'login';
      applyAuthModeUI();
    };
  }
  applyAuthModeUI();

  if (elAuthForm) {
    elAuthForm.onsubmit = async (ev) => {
      ev.preventDefault();
      elAuthErr.textContent = '';
      const email = document.getElementById('auth-email').value.trim();
      const password = document.getElementById('auth-password').value;
      const displayName = document.getElementById('auth-name').value.trim();
      try {
        let recaptchaToken = null;
        if (authPublicConfig.recaptcha_enabled && window.grecaptcha && recaptchaWidgetId !== null) {
          recaptchaToken = window.grecaptcha.getResponse(recaptchaWidgetId);
          if (!recaptchaToken) {
            elAuthErr.textContent = 'Silakan selesaikan verifikasi Google reCAPTCHA terlebih dahulu.';
            return;
          }
        }
        const path = authMode === 'register' ? '/api/v2/developer/auth/register' : '/api/v2/developer/auth/login';
        const body = authMode === 'register'
          ? { email, password, display_name: displayName || undefined, recaptcha_token: recaptchaToken }
          : { email, password, recaptcha_token: recaptchaToken };
        const res = await apiFetch(path, { method: 'POST', body: JSON.stringify(body) });
        sessionStorage.setItem(SESSION_STORAGE_KEY, res.session_token);
        currentUser = res.account;
        updateHeaderState();
        showToast(`Selamat datang, ${currentUser.display_name}!`);
        renderActiveTab();
      } catch (err) {
        elAuthErr.textContent = err.message;
        if (window.grecaptcha && recaptchaWidgetId !== null) {
          try { window.grecaptcha.reset(recaptchaWidgetId); } catch { /* ignore */ }
        }
      }
    };
  }

  if (elBtnGoogleLogin) {
    elBtnGoogleLogin.onclick = () => {
      if (authPublicConfig.supabase_url) {
        const redirectTo = encodeURIComponent(`${window.location.origin}/developer`);
        window.location.href = `${authPublicConfig.supabase_url}/auth/v1/authorize?provider=google&redirect_to=${redirectTo}`;
      } else {
        showToast('Google Login siap dipakai setelah SUPABASE_URL & Google Provider diaktifkan di Supabase Dashboard.');
      }
    };
  }

  if (elBtnLogout) {
    elBtnLogout.onclick = async () => {
      try { await apiFetch('/api/v2/developer/auth/logout', { method: 'POST', body: '{}' }); } catch { /* ignore */ }
      sessionStorage.removeItem(SESSION_STORAGE_KEY);
      currentUser = null;
      lastCreatedSecret = null;
      updateHeaderState();
      renderActiveTab();
      showToast('Berhasil logout.');
    };
  }

  if (elBtnAdminKey) {
    elBtnAdminKey.onclick = () => {
      const k = window.prompt('Masukkan Platform Admin API Key (disimpan di sessionStorage tab ini saja):', getAdminApiKey());
      if (k === null) return;
      if (k.trim()) sessionStorage.setItem(ADMIN_KEY_STORAGE, k.trim());
      else sessionStorage.removeItem(ADMIN_KEY_STORAGE);
      updateHeaderState();
      if (hasAdminAccess()) setTab('admin');
    };
  }

  document.querySelectorAll('.dev-tab').forEach((btn) => {
    btn.onclick = () => setTab(btn.dataset.tab);
  });

  async function handleOAuthHashCallback() {
    const hash = window.location.hash || '';
    if (!hash.includes('access_token=')) return;
    const params = new URLSearchParams(hash.replace(/^#/, ''));
    const accessToken = params.get('access_token');
    if (!accessToken) return;
    // Clean token from URL immediately
    try { window.history.replaceState(null, '', window.location.pathname); } catch { /* ignore */ }
    try {
      const res = await apiFetch('/api/v2/developer/auth/supabase-exchange', {
        method: 'POST',
        body: JSON.stringify({ access_token: accessToken }),
      });
      sessionStorage.setItem(SESSION_STORAGE_KEY, res.session_token);
      currentUser = res.account;
      showToast(`Login Google berhasil. Selamat datang, ${currentUser.display_name}!`);
    } catch (err) {
      elAuthErr.textContent = err.message;
    }
  }

  async function boot() {
    try {
      authPublicConfig = await apiFetch('/api/v2/developer/auth/config');
      if (authPublicConfig.recaptcha_enabled && authPublicConfig.recaptcha_site_key) {
        loadRecaptchaWidget(authPublicConfig.recaptcha_site_key);
      }
    } catch { /* ignore */ }
    await handleOAuthHashCallback();
    try {
      const m = await apiFetch('/api/v2/developer/models');
      const ready = Boolean(m.runtime && m.runtime.inference_ready);
      elRuntimePill.textContent = ready ? '● BUMBLECORE RUNTIME READY' : '● RUNTIME OFFLINE (CONTROL PLANE)';
    } catch {
      elRuntimePill.textContent = '● STATUS UNKNOWN';
    }
    if (getSessionToken()) {
      try {
        const me = await apiFetch('/api/v2/developer/auth/me');
        currentUser = me.account;
      } catch {
        sessionStorage.removeItem(SESSION_STORAGE_KEY);
        currentUser = null;
      }
    }
    updateHeaderState();
    setTab(activeTab);
  }

  async function renderSecurityCenter(panel) {
    panel.innerHTML = '<div class="dev-sub">Memuat G-IDFAS Security Center...</div>';
    const withTimeout = (promise, label, ms = 30000) =>
      Promise.race([
        promise,
        new Promise((_, reject) => setTimeout(() => reject(new Error(`${label} timeout (${ms / 1000}s)`)), ms)),
      ]);
    try {
      const results = await Promise.allSettled([
        withTimeout(apiFetch('/api/v2/admin/security/overview'), 'overview'),
        withTimeout(apiFetch('/api/v2/admin/security/events?limit=25'), 'events'),
        withTimeout(apiFetch('/api/v2/admin/security/incidents?limit=20'), 'incidents'),
        withTimeout(apiFetch('/api/v2/admin/security/threats?limit=20'), 'threats'),
        withTimeout(apiFetch('/api/v2/admin/security/firewall?limit=20'), 'firewall'),
      ]);
      const errors = results
        .filter((r) => r.status === 'rejected')
        .map((r) => (r.reason && r.reason.message) || String(r.reason));
      const ov = results[0].status === 'fulfilled' ? results[0].value : {};
      const evRes = results[1].status === 'fulfilled' ? results[1].value : {};
      const incRes = results[2].status === 'fulfilled' ? results[2].value : {};
      const thrRes = results[3].status === 'fulfilled' ? results[3].value : {};
      const fwRes = results[4].status === 'fulfilled' ? results[4].value : {};
      const o = ov.overview || {};
      const comps = ov.components || {};
      const events = evRes.events || [];
      const incidents = incRes.incidents || [];
      const threats = thrRes.indicators || [];
      const fwActions = fwRes.actions || [];
      const warnBanner = errors.length
        ? `<div class="dev-card" style="margin-bottom:12px;border-color:#f59e0b"><div class="dev-sub" style="color:#fbbf24">⚠️ Sebagian data gagal/lambat dimuat: ${escapeHtml(errors.join(' · '))}</div></div>`
        : '';
      panel.innerHTML = `${warnBanner}
        <div class="dev-card">
          <div class="dev-row" style="justify-content:space-between;align-items:center">
            <div>
              <h3 style="margin:0">🛡️ G-IDFAS Security Center</h3>
              <div class="dev-sub">Posture: <b>${escapeHtml(ov.security_posture || 'UNKNOWN')}</b> · Mode: <b>${escapeHtml(ov.mode || 'ALERT_ONLY')}</b> · DB: ${comps.database?.healthy ? 'OK' : 'ERR'} · Cloudflare: ${comps.cloudflare_integration?.configured ? (comps.cloudflare_integration?.healthy ? 'CONNECTED' : 'DEGRADED') : 'NOT CONFIGURED'}</div>
            </div>
            <button class="obs-btn" id="btn-gidfas-cf-sync">🔄 Sync Cloudflare Events</button>
          </div>
          <div class="dev-grid" style="margin-top:12px">
            <div class="dev-stat"><div class="dev-sub">Total Threats</div><div class="dev-val">${Number(o.total_threats || 0)}</div></div>
            <div class="dev-stat"><div class="dev-sub">Blocked Attempts</div><div class="dev-val">${Number(o.blocked_attempts || 0)}</div></div>
            <div class="dev-stat"><div class="dev-sub">Critical Incidents</div><div class="dev-val">${Number(o.critical_incidents || 0)}</div></div>
            <div class="dev-stat"><div class="dev-sub">Active Alerts</div><div class="dev-val">${Number(o.active_alerts || 0)}</div></div>
            <div class="dev-stat"><div class="dev-sub">Suspicious IPs</div><div class="dev-val">${Number(o.suspicious_ips || 0)}</div></div>
          </div>
        </div>
        <div class="dev-card" style="margin-top:12px">
          <h4 style="margin-top:0">Incident Management</h4>
          <table class="dev-table">
            <thead><tr><th>ID</th><th>Title</th><th>Severity</th><th>IP / Country</th><th>Hits</th><th>Status</th><th>Actions</th></tr></thead>
            <tbody>
              ${incidents.length ? incidents.map((i) => `
                <tr>
                  <td><code>${escapeHtml(i.incident_id)}</code></td>
                  <td>${escapeHtml(i.title)}</td>
                  <td><b>${escapeHtml(i.severity)}</b></td>
                  <td>${escapeHtml(i.source_ip || '')} (${escapeHtml(i.country || '-')})</td>
                  <td>${Number(i.event_count || 1)}</td>
                  <td>${escapeHtml(i.status)}</td>
                  <td>
                    <button class="obs-btn btn-inc-act" data-id="${escapeHtml(i.incident_id)}" data-st="ACKNOWLEDGED">Ack</button>
                    <button class="obs-btn btn-inc-act" data-id="${escapeHtml(i.incident_id)}" data-st="INVESTIGATING">Investigate</button>
                    <button class="obs-btn btn-inc-act" data-id="${escapeHtml(i.incident_id)}" data-st="ESCALATED">Escalate</button>
                    <button class="obs-btn btn-inc-act" data-id="${escapeHtml(i.incident_id)}" data-st="CLOSED">Close</button>
                  </td>
                </tr>
              `).join('') : '<tr><td colspan="7" class="dev-sub">Belum ada insiden tercatat.</td></tr>'}
            </tbody>
          </table>
        </div>
        <div class="dev-card" style="margin-top:12px">
          <h4 style="margin-top:0">Live Security Events</h4>
          <table class="dev-table">
            <thead><tr><th>Time</th><th>IP (ASN / Country)</th><th>Attack</th><th>Method / Path</th><th>Severity</th><th>Action</th><th>Source / Ray ID</th></tr></thead>
            <tbody>
              ${events.length ? events.map((e) => `
                <tr>
                  <td>${escapeHtml((e.created_at || '').slice(0, 19))}</td>
                  <td>${escapeHtml(e.source_ip)} (${escapeHtml(e.asn || '-')} / ${escapeHtml(e.country || '-')})</td>
                  <td>${escapeHtml(e.category)} ${e.cve_id ? `<code>${escapeHtml(e.cve_id)}</code>` : ''}</td>
                  <td><code>${escapeHtml(e.http_method)} ${escapeHtml(e.request_path)}</code></td>
                  <td><b>${escapeHtml(e.severity)}</b></td>
                  <td>${escapeHtml(e.action_taken)}</td>
                  <td>${escapeHtml(e.source)} ${e.ray_id ? `<code>${escapeHtml(e.ray_id)}</code>` : ''}</td>
                </tr>
              `).join('') : '<tr><td colspan="7" class="dev-sub">Belum ada event keamanan.</td></tr>'}
            </tbody>
          </table>
        </div>
        <div class="dev-card" style="margin-top:12px">
          <h4 style="margin-top:0">Firewall Actions & Threat Indicators</h4>
          <table class="dev-table">
            <thead><tr><th>Action ID</th><th>Target</th><th>Type</th><th>Provider</th><th>Status</th><th>Rollback</th></tr></thead>
            <tbody>
              ${fwActions.length ? fwActions.map((a) => `
                <tr>
                  <td><code>${escapeHtml(a.action_id)}</code></td>
                  <td>${escapeHtml(a.target_value)}</td>
                  <td>${escapeHtml(a.action_type)}</td>
                  <td>${escapeHtml(a.provider)}</td>
                  <td>${escapeHtml(a.status)}</td>
                  <td>${a.status === 'ACTIVE' ? `<button class="obs-btn btn-fw-rb" data-id="${escapeHtml(a.action_id)}">Rollback</button>` : '-'}</td>
                </tr>
              `).join('') : '<tr><td colspan="6" class="dev-sub">Belum ada aksi firewall otomatis.</td></tr>'}
            </tbody>
          </table>
          <div class="dev-sub" style="margin-top:10px">Tracked Threat Indicators: ${threats.length}</div>
        </div>
      `;
      const syncBtn = document.getElementById('btn-gidfas-cf-sync');
      if (syncBtn) syncBtn.onclick = async () => {
        await apiFetch('/api/v2/admin/security/cloudflare/sync', { method: 'POST' });
        await renderSecurityCenter(panel);
      };
      panel.querySelectorAll('.btn-inc-act').forEach((b) => {
        b.onclick = async () => {
          await apiFetch(`/api/v2/admin/security/incidents/${encodeURIComponent(b.dataset.id)}/transition`, {
            method: 'POST',
            body: JSON.stringify({ status: b.dataset.st, reason: `Updated via Security Center (${b.dataset.st})` }),
          });
          await renderSecurityCenter(panel);
        };
      });
      panel.querySelectorAll('.btn-fw-rb').forEach((b) => {
        b.onclick = async () => {
          await apiFetch(`/api/v2/admin/security/firewall/rollback/${encodeURIComponent(b.dataset.id)}`, {
            method: 'POST',
            body: JSON.stringify({ reason: 'Manual rollback via Security Center' }),
          });
          await renderSecurityCenter(panel);
        };
      });
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div class="dev-sub">Gagal memuat Security Center: ${escapeHtml(err.message || String(err))}</div></div>`;
    }
  }

  boot();
})();
