(() => {
  'use strict';

  const SESSION_STORAGE_KEY = 'gm_dev_session_token';
  const ADMIN_KEY_STORAGE = 'gm_admin_api_key';

  const initPath = window.location.pathname || '/developer';
  let activeTab = initPath.startsWith('/admin') ? 'admin' : 'overview';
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
    const res = await fetch(path, { ...opts, headers });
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
    if (!currentUser && !publicTabs.has(activeTab) && !(activeTab === 'admin' && hasAdminAccess())) {
      elAuthSection.style.display = 'block';
      return;
    }
    elAuthSection.style.display = 'none';

    const panel = document.getElementById(`panel-${activeTab}`);
    if (!panel) return;
    panel.style.display = 'block';

    if (activeTab === 'overview') await renderOverview(panel);
    else if (activeTab === 'keys') await renderKeys(panel);
    else if (activeTab === 'models') await renderModels(panel);
    else if (activeTab === 'playground') await renderPlayground(panel);
    else if (activeTab === 'billing') await renderBilling(panel);
    else if (activeTab === 'docs') renderDocs(panel);
    else if (activeTab === 'admin') await renderAdmin(panel);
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
            <button class="dev-btn" type="submit">+ Generate API Key</button>
          </form>
          <div class="dev-sub" style="margin-top:8px">Default scope: <code>model:inference</code>, <code>model:read</code>, <code>usage:read</code>. Secret hanya disimpan sebagai hash HMAC-SHA256 di server.</div>
        </div>

        <div class="dev-card">
          <h3>Daftar API Keys</h3>
          ${keys.length === 0 ? '<div class="dev-sub">Belum ada API Key.</div>' : `
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Nama</th><th>Masked Key</th><th>Env</th><th>Status</th><th>Scopes</th><th>Terakhir Dipakai</th><th>Aksi</th></tr></thead>
              <tbody>
                ${keys.map((k) => `
                  <tr>
                    <td>${esc(k.name)}</td>
                    <td><code>${esc(k.masked_key)}</code></td>
                    <td><span class="dev-badge ${k.environment === 'live' ? 'b-info' : 'b-warn'}">${esc(k.environment)}</span></td>
                    <td><span class="dev-badge ${k.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(k.status)}</span></td>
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
          if (cap) payload.monthly_token_limit = Number(cap);
          if (rpm) payload.rpm_limit = Number(rpm);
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
      const [bill, plansRes] = await Promise.all([
        apiFetch('/api/v2/developer/billing'),
        apiFetch('/api/v2/developer/plans'),
      ]);
      const plans = plansRes.plans || [];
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
    } catch (err) {
      panel.innerHTML = `<div class="dev-card"><div style="color:#fca5a5">${esc(err.message)}</div></div>`;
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
    panel.innerHTML = '<div class="dev-sub">Memuat Admin Console...</div>';
    try {
      const [ov, usersRes, keysRes, plansRes, auditRes] = await Promise.all([
        apiFetch('/api/v2/admin/developer/overview'),
        apiFetch('/api/v2/admin/developer/users'),
        apiFetch('/api/v2/admin/developer/keys'),
        apiFetch('/api/v2/admin/developer/plans'),
        apiFetch('/api/v2/admin/developer/audit-logs?limit=30'),
      ]);
      const a = ov.analytics || {};
      const rt = ov.runtime || {};
      const users = usersRes.users || [];
      const keys = keysRes.keys || [];
      const plans = plansRes.plans || [];
      const audits = auditRes.audit_logs || [];

      panel.innerHTML = `
        <div class="dev-grid">
          <div class="dev-card"><h3>Total Users</h3><div class="dev-kpi">${esc(a.total_users ?? 0)}</div></div>
          <div class="dev-card"><h3>Active API Keys</h3><div class="dev-kpi">${esc(a.active_api_keys ?? 0)}</div></div>
          <div class="dev-card"><h3>API Traffic</h3><div class="dev-kpi">${esc(a.total_requests ?? 0)} req</div><div class="dev-sub">Sukses: ${esc(a.succeeded_requests ?? 0)} · Error: ${esc(a.error_requests ?? 0)}</div></div>
          <div class="dev-card"><h3>Total Tokens</h3><div class="dev-kpi">${Number(a.total_tokens || 0).toLocaleString('id-ID')}</div></div>
          <div class="dev-card"><h3>Pendapatan Aktual (Net)</h3><div class="dev-kpi">${esc(fmtMoney(a.actual_net_revenue_minor, 'IDR'))}</div><div class="dev-sub">Gross: ${esc(fmtMoney(a.actual_gross_revenue_minor, 'IDR'))} · Top-up: ${esc(fmtMoney(a.total_topups_minor, 'IDR'))}</div></div>
          <div class="dev-card"><h3>Inference Runtime</h3><div class="dev-kpi">${rt.inference_ready ? '<span class="dev-badge b-ok">READY</span>' : '<span class="dev-badge b-warn">OFFLINE</span>'}</div><div class="dev-sub">Authorized GUNE Nodes: ${esc(rt.authorized_inference_nodes ?? 0)}</div></div>
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <h3>Pengguna & Aktivasi Paket Manual</h3>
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

        <div class="dev-card" style="margin-bottom:14px">
          <h3>API Keys Metadata (Tanpa Secret)</h3>
          <div style="overflow-x:auto">
            <table class="dev-table">
              <thead><tr><th>Key ID</th><th>User ID</th><th>Nama</th><th>Masked</th><th>Status</th><th>Aksi</th></tr></thead>
              <tbody>
                ${keys.map((k) => `
                  <tr>
                    <td><code>${esc(k.key_id)}</code></td>
                    <td><code>${esc(k.user_id)}</code></td>
                    <td>${esc(k.name)}</td>
                    <td><code>${esc(k.masked_key)}</code></td>
                    <td><span class="dev-badge ${k.status === 'ACTIVE' ? 'b-ok' : 'b-err'}">${esc(k.status)}</span></td>
                    <td>${k.status === 'ACTIVE' ? `<button class="dev-btn danger btn-adm-revkey" data-kid="${esc(k.key_id)}">Revoke</button>` : '—'}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>
        </div>

        <div class="dev-card" style="margin-bottom:14px">
          <div class="dev-row" style="justify-content:space-between;margin-bottom:8px">
            <h3 style="margin:0">Konfigurasi Paket &amp; Tarif (DB Live)</h3>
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

  boot();
})();
