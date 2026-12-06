// Credit Risk Assessment Assistant - frontend.
// Every answer comes from POST /api/chat* -> run_agent on the server. This file only renders.
import { marked } from 'marked';
import DOMPurify from 'dompurify';
import { AgentScene } from './scene.js';
import { GraphView, LABEL_STYLE, escapeHtml } from './graph3d.js';
import { hbar, groupedHbar, tableView } from './charts.js';

const gsap = window.gsap;
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
marked.setOptions({ breaks: true, gfm: true });
const md = (text) => DOMPurify.sanitize(marked.parse(String(text ?? '')));

const TOOL_META = {
  ml: { name: 'ML model', tool: 'predict_credit_risk', color: '#8b5cf6' },
  rag: { name: 'ChromaDB', tool: 'search_lending_docs', color: '#0ea5c6' },
  neo4j: { name: 'Neo4j', tool: 'query_lending_graph', color: '#10b981' },
  multi: { name: 'Multi-tool', color: '#c7d2fe' },
};
const TOOL_KEY = { predict_credit_risk: 'ml', search_lending_docs: 'rag', query_lending_graph: 'neo4j' };

const S = {
  config: null,
  sessionId: null,
  session: null,
  turns: [],          // {id, user, view}
  selected: null,
  view: 'assistant',
  busy: false,
  health: null,
  graphFacts: { entities: [], relationships: [] },
  insightsLoaded: false,
};

let scene, graph;

// Entrance animation that can never leave content hidden: explicit end values, inline styles
// cleared afterwards (so CSS such as :disabled and the top bar's stacking order apply again), and
// a timer that jumps to the end if requestAnimationFrame is paused (background tab, hidden window).
const ANIM_CLEAR = 'transform,translate,rotate,scale,opacity';
function animIn(targets, fromVars, toVars) {
  if (!gsap || reducedMotion) return null;
  const tw = gsap.fromTo(targets, fromVars, { ...toVars, clearProps: ANIM_CLEAR });
  setTimeout(() => { if (tw.progress() < 1) tw.progress(1); }, (tw.delay() + tw.totalDuration()) * 1000 + 400);
  return tw;
}

// CSS entrance animation for a newly added chat message (see .msg.fresh in app.css)
function fresh(el, ms = 700) {
  el.classList.add('fresh');
  setTimeout(() => el.classList.remove('fresh'), ms);
  return el;
}

// --------------------------------------------------------------------------- API
async function api(path, { method = 'GET', body } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (e) {
    const err = new Error('The UI server is unreachable. Check that `python app.py` is still running.');
    err.network = true;
    throw err;
  }
  let data = null;
  try { data = await res.json(); } catch { data = null; }
  if (!res.ok) {
    const err = new Error(data?.message || `Request failed (${res.status}).`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function toast(text, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = text;
  $('#toasts').appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; el.style.transition = 'opacity .4s'; setTimeout(() => el.remove(), 400); }, 4200);
}

// --------------------------------------------------------------------------- boot
async function boot() {
  scene = new AgentScene($('#bg'), { reducedMotion });
  if (!scene.ok) document.body.classList.add('no-webgl');

  $('#enter').addEventListener('click', enterApp, { once: true });

  animIn('.landing-inner > *', { y: 24, opacity: 0 }, { y: 0, opacity: 1, duration: 0.9, stagger: 0.09, ease: 'power3.out', delay: 0.15 });

  try {
    S.config = await api('/api/config');
  } catch (e) {
    toast(e.message, 'err');
  }
  await ensureSession();
  wireApp();
  refreshHealth();
  setInterval(refreshHealth, 30000);
}

async function enterApp() {
  const landing = $('#landing');
  const app = $('#app');
  if (gsap && !reducedMotion) {
    // never wait on the animation alone: a background tab pauses requestAnimationFrame
    const fade = gsap.to(landing, { opacity: 0, scale: 1.06, duration: 0.7, ease: 'power2.in' });
    await Promise.race([fade, new Promise((r) => setTimeout(r, 900))]);
    fade.kill();
  }
  landing.hidden = true;
  app.hidden = false;
  scene.warpIn();
  moveInk();
  animIn('.topbar', { y: -40, opacity: 0 }, { y: 0, opacity: 1, duration: 0.8, ease: 'power3.out', delay: 0.5 });
  animIn('#view-assistant .panel', { y: 40, opacity: 0 }, { y: 0, opacity: 1, duration: 0.9, stagger: 0.12, ease: 'power3.out', delay: 0.7 });
  $('#message').focus();
}

async function ensureSession(forceNew = false) {
  const saved = forceNew ? null : sessionStorage.getItem('cra_session');
  try {
    const data = await api('/api/session', { method: 'POST', body: { session_id: saved } });
    S.sessionId = data.session.session_id;
    S.session = data.session;
    sessionStorage.setItem('cra_session', S.sessionId);
    if (saved && saved === S.sessionId) await restoreSession();
  } catch (e) {
    toast(e.message, 'err');
  }
  updateStatePill();
}

async function restoreSession() {
  try {
    const data = await api(`/api/session/${S.sessionId}`);
    S.session = data.session;
    for (const t of data.turns || []) addTurn({ text: t.user?.text, type: t.user?.type }, t.view, { animate: false });
  } catch { /* nothing to restore */ }
}

// --------------------------------------------------------------------------- shell
function wireApp() {
  // welcome message inside the chat
  const sys = document.createElement('div');
  sys.className = 'msg system';
  sys.innerHTML = `<div class="msg-meta"><span class="kind answer">Welcome</span></div>
    <div class="msg-body"><p>Ask about an applicant's credit risk, lending documents or loan policies. The agent picks the
    ML model, the document search or the policy graph, and every reply shows which tools ran and what they returned.</p></div>`;
  $('#chat-log').prepend(fresh(sys));

  $$('.tabs button').forEach((b) => b.addEventListener('click', () => switchView(b.dataset.view)));
  window.addEventListener('resize', moveInk);

  // examples
  const ex = $('#examples');
  for (const e of S.config?.examples || []) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'example';
    b.innerHTML = `<i style="background:${TOOL_META[e.tool]?.color}"></i>${escapeHtml(e.label)}`;
    b.title = e.text;
    b.addEventListener('click', () => { $('#message').value = e.text; $('#message').focus(); autoGrow(); });
    ex.appendChild(b);
  }

  // composer
  const ta = $('#message');
  ta.addEventListener('input', autoGrow);
  ta.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); }
  });
  $('#composer').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = ta.value.trim();
    if (!text) { $('#composer-error').textContent = 'Please type a question before sending.'; ta.focus(); return; }
    $('#composer-error').textContent = '';
    ta.value = '';
    autoGrow();
    sendChat('/api/chat', { message: text }, { text, type: 'message' });
  });

  // applicant dialog
  const dlg = $('#applicant-dialog');
  buildFields($('#applicant-fields'), S.config?.fields || [], { prefix: 'ap' });
  $('#open-applicant').addEventListener('click', () => dlg.showModal());
  $('#applicant-cancel').addEventListener('click', () => dlg.close());
  $('#applicant-form').addEventListener('submit', (e) => {
    if (e.submitter?.value === 'cancel') return;
    e.preventDefault();
    const form = $('#applicant-form');
    const { values, ok } = readFields(form, S.config.fields);
    if (!ok) return;
    const question = form.elements.__question.value.trim();
    dlg.close();
    const preview = `Applicant form submitted${question ? `: ${question}` : ''}`;
    sendChat('/api/chat/applicant', { values, question: question || null }, { text: preview, type: 'applicant_form' }, form);
  });

  // session menu
  const mBtn = $('#session-menu-btn'), menu = $('#session-menu');
  mBtn.addEventListener('click', () => { menu.hidden = !menu.hidden; mBtn.setAttribute('aria-expanded', String(!menu.hidden)); });
  document.addEventListener('click', (e) => { if (!e.target.closest('.menu')) menu.hidden = true; });
  menu.addEventListener('click', (e) => {
    const act = e.target.dataset.act;
    menu.hidden = true;
    if (act === 'new') newConversation();
    if (act === 'md' || act === 'json') exportReport(act);
  });

  // scenario + graph
  buildScenarioForms();
  $('#run-scenario').addEventListener('click', runScenario);
  $('#fill-example').addEventListener('click', fillScenarioExample);
  $('#graph-ask').addEventListener('click', askGraphOverview);
  $('#graph-clear').addEventListener('click', () => { graph?.clear(); S.graphFacts = { entities: [], relationships: [] }; updateGraphChrome(); });

  // a restored conversation (page reload) keeps its last reply selected in the inspector
  if (S.turns.length) selectTurn(S.turns.length - 1);
  else renderInspector(null);
}

function autoGrow() {
  const ta = $('#message');
  ta.style.height = 'auto';
  ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`;
}

function moveInk() {
  const active = $(`.tabs button[data-view="${S.view}"]`);
  const ink = $('.tab-ink');
  if (!active || !ink) return;
  ink.style.left = `${active.offsetLeft}px`;
  ink.style.width = `${active.offsetWidth}px`;
}

function switchView(name) {
  if (name === S.view) return;
  const to = $(`#view-${name}`);
  $$('.tabs button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.view === name)));
  const prev = S.view;
  S.view = name;
  moveInk();
  scene.goTo(name);
  if (prev === 'graph') graph?.stop();
  // swap at once (an exit animation that had to finish first could leave the old view showing,
  // or race with a second quick tab click), then animate the new view in
  $$('main > .view').forEach((v) => { v.hidden = v !== to; });
  animIn(to.children, { y: 26, opacity: 0, rotateX: 6 }, { y: 0, opacity: 1, rotateX: 0, duration: 0.6, stagger: 0.07, ease: 'power3.out' });
  if (name === 'graph') enterGraph();
  if (name === 'insights') loadInsights();
  if (name === 'system') renderSystem();
}

// --------------------------------------------------------------------------- forms
function buildFields(container, specs, { prefix, toggles = false } = {}) {
  container.innerHTML = '';
  for (const f of specs) {
    const id = `${prefix}-${f.name}`;
    const wrap = document.createElement('div');
    wrap.className = 'field' + (toggles ? ' changed-off' : '');
    wrap.dataset.field = f.name;
    let input;
    if (f.type === 'choice') {
      input = `<select id="${id}" name="${f.name}"><option value="">Select…</option>${
        f.choices.map((c) => `<option value="${c.value}">${escapeHtml(c.label)}</option>`).join('')}</select>`;
    } else {
      input = `<input id="${id}" name="${f.name}" type="text" inputmode="decimal" autocomplete="off" placeholder="${escapeHtml(f.placeholder || '')}" />`;
    }
    const toggle = toggles ? `<span class="toggle"><input type="checkbox" data-toggle="${f.name}" aria-label="Change ${escapeHtml(f.label)}" /></span>` : '';
    wrap.innerHTML = `<label for="${id}"><span class="row gap-s">${toggle}${escapeHtml(f.label)}${f.unit ? ` <span class="hint">(${escapeHtml(f.unit)})</span>` : ''}</span></label>
      ${input}<code class="fname">${f.name}</code><span class="hint">${escapeHtml(f.help || '')}</span><span class="err" aria-live="polite"></span>`;
    container.appendChild(wrap);
    if (toggles) {
      const el = wrap.querySelector('input:not([type=checkbox]), select');
      el.disabled = true;
      wrap.querySelector('[data-toggle]').addEventListener('change', (e) => {
        el.disabled = !e.target.checked;
        wrap.classList.toggle('changed-off', !e.target.checked);
        if (e.target.checked) el.focus();
      });
    }
  }
}

// UI-level checks only: present + number parses. Authoritative checks happen in the ML tool.
function readFields(container, specs, { onlyEnabled = false } = {}) {
  const values = {};
  let ok = true;
  for (const f of specs) {
    const wrap = container.querySelector(`.field[data-field="${f.name}"]`);
    if (!wrap) continue;
    const el = wrap.querySelector('input:not([type=checkbox]), select');
    if (onlyEnabled && el.disabled) continue;
    const raw = el.value.trim();
    let err = '';
    if (!raw) err = `${f.label} is required.`;
    else if (f.type === 'number' && !Number.isFinite(Number(raw.replace(/[,$%]/g, '')))) err = `${f.label} must be a number.`;
    setFieldError(wrap, err);
    if (err) ok = false;
    else values[f.name] = f.type === 'number' ? raw.replace(/[,$%]/g, '') : raw;
  }
  if (!ok) container.querySelector('.field.invalid input, .field.invalid select')?.focus();
  return { values, ok };
}

function setFieldError(wrap, msg) {
  wrap.classList.toggle('invalid', Boolean(msg));
  wrap.querySelector('.err').textContent = msg || '';
}

function applyServerErrors(container, errors = {}) {
  for (const [name, msg] of Object.entries(errors)) {
    const wrap = container.querySelector(`.field[data-field="${name}"]`);
    if (wrap && typeof msg === 'string') setFieldError(wrap, msg);
  }
}

// --------------------------------------------------------------------------- chat
async function sendChat(path, body, userEntry, formEl = null, clarifyEl = null) {
  if (S.busy) { toast('The assistant is still working on the previous message.'); return; }
  S.busy = true;
  setComposerBusy(true);
  const userMsg = addUserBubble(userEntry);
  const thinking = addThinking();
  scene.setThinking(true);
  const started = performance.now();
  try {
    const data = await api(path, { method: 'POST', body: { ...body, session_id: S.sessionId } });
    thinking.remove();
    if (data.session) { S.session = data.session; S.sessionId = data.session.session_id; sessionStorage.setItem('cra_session', S.sessionId); }
    if (clarifyEl) clarifyEl.classList.add('done');
    addTurn(userEntry, data, { userMsg, elapsed: performance.now() - started });
  } catch (e) {
    thinking.remove();
    if (e.status === 422 && (formEl || clarifyEl)) {
      userMsg.remove();
      applyServerErrors(formEl || clarifyEl, e.data?.errors);
      toast(e.message, 'err');
      if (formEl === $('#applicant-form')) $('#applicant-dialog').showModal();
    } else if (e.status === 422) {
      userMsg.remove();
      $('#composer-error').textContent = e.message;
    } else {
      addNetworkError(e, () => { userMsg.remove(); sendChat(path, body, userEntry, formEl, clarifyEl); });
    }
  } finally {
    S.busy = false;
    scene.setThinking(false);
    setComposerBusy(false);
    updateStatePill();
  }
}

function setComposerBusy(on) {
  $('#send').disabled = on;
  $('#send').textContent = on ? 'Working…' : 'Send';
}

function addUserBubble(entry) {
  const el = document.createElement('div');
  el.className = 'msg user';
  el.textContent = entry.text;
  $('#chat-log').appendChild(fresh(el));
  scrollChat();
  return el;
}

function addThinking() {
  const el = document.createElement('div');
  el.className = 'msg assistant';
  el.innerHTML = `<div class="thinking"><span class="orb" aria-hidden="true"></span>
    <div><b>The agent is working…</b><div class="muted small">Planning, then up to ${S.config?.max_cycles || 5} decision cycles across the ML model, ChromaDB and Neo4j. <span data-secs>0s</span></div></div></div>`;
  $('#chat-log').appendChild(fresh(el));
  const t0 = Date.now();
  const timer = setInterval(() => {
    if (!el.isConnected) return clearInterval(timer);
    el.querySelector('[data-secs]').textContent = `${Math.round((Date.now() - t0) / 1000)}s`;
  }, 1000);
  scrollChat();
  return el;
}

function addNetworkError(err, retry) {
  const el = document.createElement('div');
  el.className = 'msg assistant error';
  el.innerHTML = `<div class="msg-meta"><span class="kind error">Recoverable error</span></div>
    <div class="msg-body">${escapeHtml(err.message)}</div><div class="retry-row"><button class="btn btn-sm">Retry</button></div>`;
  el.querySelector('button').addEventListener('click', () => { el.remove(); retry(); });
  $('#chat-log').appendChild(fresh(el));
  scrollChat();
}

function scrollChat() {
  const log = $('#chat-log');
  requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; });
}

function toolChips(view) {
  const used = [...new Set((view.iteration_summary || []).filter((r) => r.tool_key).map((r) => r.tool_key))];
  return used.map((k) => `<span class="chip ${k}"><i></i>${TOOL_META[k].name}</span>`).join('');
}

function addTurn(userEntry, view, { userMsg = null, animate = true, elapsed = null } = {}) {
  if (!userMsg && userEntry?.text) addUserBubble(userEntry);
  const id = S.turns.length;
  S.turns.push({ id, user: userEntry, view });
  const el = document.createElement('div');
  const kind = view.kind || 'answer';
  const degraded = kind === 'error' || Boolean(view.degraded);
  el.className = `msg assistant${degraded ? ' error' : ''}`;
  el.dataset.turn = id;
  let kindLabel = { answer: 'Answer', question: 'Needs information', error: 'Recoverable error' }[kind] || kind;
  if (view.degraded && kind === 'answer') kindLabel = 'Partial answer · service unavailable';
  const meta = [`<span class="kind ${degraded ? 'error' : kind}">${kindLabel}</span>`, toolChips(view)];
  if (view.cycles) meta.push(`<span class="chip">${view.cycles} cycle${view.cycles > 1 ? 's' : ''}</span>`);
  if (elapsed) meta.push(`<span class="chip">${(elapsed / 1000).toFixed(1)}s</span>`);
  el.innerHTML = `<div class="msg-meta">${meta.join('')}</div><div class="msg-body">${md(view.response)}</div>`;

  if (view.sent_message && userEntry?.type !== 'message') {
    const d = document.createElement('details');
    d.className = 'sent-as';
    d.innerHTML = `<summary>Exact message sent to the agent</summary><div>${escapeHtml(view.sent_message)}</div>`;
    el.appendChild(d);
  }
  if (degraded) {
    const row = document.createElement('div');
    row.className = 'retry-row';
    row.innerHTML = '<button class="btn btn-sm">Check services</button>';
    row.querySelector('button').addEventListener('click', (e) => { e.stopPropagation(); switchView('system'); });
    el.appendChild(row);
  }
  if (kind === 'question' && view.missing_field_schema?.length) el.appendChild(clarifyCard(view));
  el.addEventListener('click', (e) => { if (!e.target.closest('.clarify, details, button, a')) selectTurn(id); });
  $('#chat-log').appendChild(fresh(el));
  scrollChat();
  selectTurn(id);
  collectGraph(view);
  if (animate) scene.replay(view.iteration_summary || []);
  if ((view.service_alerts || []).length) refreshHealth(true);
}

function clarifyCard(view) {
  const card = document.createElement('div');
  card.className = 'clarify';
  const n = S.session?.message_count;
  card.innerHTML = `<h4>The agent needs these model inputs</h4>
    <p class="note">Fields requested by the agent: <code>${view.missing_fields.map(escapeHtml).join('</code>, <code>')}</code>.
    Nothing is guessed. Your answer resumes the same conversation${n ? ` (state kept: ${n} messages)` : ''}.</p>
    <div class="field-grid"></div>
    <div class="row gap-s" style="justify-content:flex-end"><button class="btn btn-primary btn-sm" type="button">Send to agent</button></div>`;
  buildFields(card.querySelector('.field-grid'), view.missing_field_schema, { prefix: `cl${S.turns.length}` });
  card.querySelector('button.btn-primary').addEventListener('click', () => {
    const known = view.missing_field_schema.filter((f) => !f.unknown);
    const { values, ok } = readFields(card, known);
    if (!ok) return;
    const human = known.map((f) => {
      const v = values[f.name];
      const label = f.type === 'choice' ? (f.choices.find((c) => c.value === v)?.label || v) : v;
      return `${f.label}: ${label}${f.unit && f.type === 'number' ? ` ${f.unit}` : ''}`;
    }).join('\n');
    sendChat('/api/chat/fields', { values, fields: view.missing_fields }, { text: human, type: 'fields' }, null, card);
  });
  return card;
}

function selectTurn(id) {
  S.selected = id;
  $$('.msg.assistant').forEach((m) => m.classList.toggle('selected', Number(m.dataset.turn) === id));
  const t = S.turns[id];
  renderInspector(t?.view || null, id);
}

function updateStatePill() {
  const pill = $('#state-pill');
  const s = S.session;
  if (!s || !s.message_count) { pill.textContent = 'state: new conversation'; pill.classList.remove('pending'); return; }
  const pending = s.pending_fields?.length;
  pill.textContent = `state: ${s.message_count} messages${pending ? ` · waiting for ${pending} field${pending > 1 ? 's' : ''}` : ''}`;
  pill.classList.toggle('pending', Boolean(pending));
}

async function newConversation() {
  await ensureSession(true);
  S.turns = [];
  $$('#chat-log .msg:not(.system)').forEach((m) => m.remove());
  renderInspector(null);
  toast('Started a new conversation.');
}

function exportReport(fmt) {
  if (!S.sessionId) return;
  const a = document.createElement('a');
  a.href = `/api/session/${S.sessionId}/report?format=${fmt}`;
  a.download = '';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

// --------------------------------------------------------------------------- inspector
function section(cls, icon, title, src, body, delay = 0) {
  return `<section class="section fresh ${cls}" style="animation-delay:${delay}ms"><div class="section-head"><span class="ico">${icon}</span><h3>${title}</h3><span class="src">${src}</span></div><div class="section-body">${body}</div></section>`;
}

function gaugeSvg(p, id) {
  const pctVal = Math.max(0, Math.min(1, Number(p) || 0));
  const r = 58, c = Math.PI * r;
  return `<svg class="gauge" viewBox="0 0 150 92" width="150" role="img" aria-label="Estimated default probability ${(pctVal * 100).toFixed(1)} percent">
    <defs><linearGradient id="g${id}" x1="0" x2="1"><stop offset="0" stop-color="#6d5dfc"/><stop offset="1" stop-color="#b9a6ff"/></linearGradient></defs>
    <path d="M17 80 A58 58 0 0 1 133 80" fill="none" stroke="rgba(148,163,255,.15)" stroke-width="12" stroke-linecap="round"/>
    <path class="gauge-arc" d="M17 80 A58 58 0 0 1 133 80" fill="none" stroke="url(#g${id})" stroke-width="12" stroke-linecap="round"
      stroke-dasharray="${c}" stroke-dashoffset="${c}" data-target="${c * (1 - pctVal)}"/>
    <text x="75" y="70" text-anchor="middle" font-size="22" font-weight="700" fill="#e8ecff">${(pctVal * 100).toFixed(1)}%</text>
    <text x="75" y="88" text-anchor="middle" font-size="9.5" fill="#a7b0d6">est. default probability</text></svg>`;
}

function animateGauges(root) {
  $$('.gauge-arc', root).forEach((arc) => {
    const target = Number(arc.dataset.target);
    if (gsap && !reducedMotion) {
      const tw = gsap.to(arc, { strokeDashoffset: target, duration: 1.4, ease: 'power3.out', delay: 0.2 });
      setTimeout(() => { if (tw.progress() < 1) tw.progress(1); }, 2000);
    } else arc.setAttribute('stroke-dashoffset', target);
  });
}

function riskText(label) {
  if (label === 'high_risk') return 'Higher estimated risk';
  if (label === 'low_risk') return 'Lower estimated risk';
  return label || 'Unknown';
}

function predictionBody(p, idx) {
  if (p.status !== 'ok') return '<p class="muted">The model did not return an estimate.</p>';
  const inputs = (p.inputs_used || []).map((i) => `<tr><td>${escapeHtml(i.label)} <code>${i.field}</code></td><td>${escapeHtml(i.value)}</td></tr>`).join('');
  const corrected = Object.entries(p.inputs_corrected || {}).map(([k, v]) => `<li><code>${escapeHtml(k)}</code>: ${escapeHtml(v)}</li>`).join('');
  return `<div class="gauge-wrap">${gaugeSvg(p.default_probability, `p${idx}-${Math.random().toString(36).slice(2, 7)}`)}
      <div><div class="estimate-label">Model estimate</div>
      <div class="risk-label">${riskText(p.risk_label)}</div>
      <div class="muted small">Category <code>${escapeHtml(p.risk_label)}</code> · probability <code>${escapeHtml(p.default_probability)}</code></div>
</div></div>
    ${inputs ? `<table class="kv"><tbody>${inputs}</tbody></table><p class="muted small" style="margin:6px 0 0">Only these 8 inputs reach the model; other details (credit score, savings, age) are not model inputs.</p>` : ''}
    ${corrected ? `<p class="small" style="margin:8px 0 0">Inputs corrected from your own words:</p><ul class="lim-list">${corrected}</ul>` : ''}`;
}

function ragBody(r, ri) {
  if (!r.matches.length) return `<p class="muted">No passages matched${r.query ? ` “${escapeHtml(r.query)}”` : ''}.</p>`;
  return `${r.query ? `<div class="query-line">Query sent by the agent: <code>${escapeHtml(r.query)}</code></div>` : ''}
    ${r.matches.map((m, i) => `<div class="match">
      <div class="match-head"><span class="match-title">${escapeHtml(m.source_title || m.source_file || 'Unknown source')}</span>
      ${m.page_label ? `<span class="match-page">page ${m.page_label}</span>` : ''}</div>
      ${m.source_path ? `<div class="match-path" title="source path from Chroma metadata">${escapeHtml(m.source_path)}</div>` : '<div class="match-path">No source path in tool metadata</div>'}
      <div class="match-text" id="mt-${ri}-${i}">${escapeHtml(m.text)}</div>
      <button class="link-btn" data-expand="mt-${ri}-${i}">Show full passage</button></div>`).join('')}`;
}

function graphBody(g) {
  const params = Object.entries(g.parameters || {}).map(([k, v]) => `${k}=${v}`).join(', ');
  const facts = g.facts.length ? `<ul class="facts">${g.facts.map((f) => `<li>${escapeHtml(f)}</li>`).join('')}</ul>` : '';
  const ents = g.entities.map((e) => `<span class="entity" title="${escapeHtml(e.description || '')}"><span class="d" style="background:${(LABEL_STYLE[e.label] || {}).css || '#999'}"></span>${escapeHtml(e.name || e.id)}</span>`).join('');
  return `<div class="query-line">Intent <code>${escapeHtml(g.intent)}</code>${params ? ` · <code>${escapeHtml(params)}</code>` : ''}</div>
    ${facts || (g.entities.length ? '' : '<p class="muted">No matching graph entities.</p>')}
    ${ents ? `<div class="entities">${ents}</div>` : ''}
    ${g.entities.length ? '<button class="btn btn-ghost btn-sm" data-open-graph style="margin-top:10px">View in 3D graph →</button>' : ''}`;
}

function iterBody(rows) {
  if (!rows.length) return '<p class="muted">No agent actions were recorded for this reply.</p>';
  return `<table class="iter"><thead><tr><th>Cycle</th><th>Action</th><th>Tool</th><th>Status</th></tr></thead><tbody>${
    rows.map((r) => `<tr><td><span class="cycle-dot">${r.cycle ?? '-'}</span></td><td>${escapeHtml(r.action)}</td>
      <td>${r.tool ? `<span class="chip ${r.tool_key || ''}"><i></i>${escapeHtml(r.tool)}</span>` : '<span class="muted">—</span>'}</td>
      <td><span class="status ${escapeHtml(r.status)}">${escapeHtml(r.status)}</span>${r.error_code ? ` <code>${escapeHtml(r.error_code)}</code>` : ''}</td></tr>`).join('')
  }</tbody></table><p class="muted small" style="margin:8px 0 0">What the agent did, from its action log. Hidden reasoning is never shown.</p>`;
}

function renderInspector(view, id = null) {
  const body = $('#inspector');
  if (!view) {
    $('#inspector-turn').textContent = 'No reply selected';
    body.innerHTML = `<div class="inspector-empty"><div class="big">◇</div><p><b>Evidence appears here.</b></p>
      <p class="muted small">Each reply is split into the model estimate, retrieved policy passages, graph facts and the agent's iteration summary, so estimates are never confused with retrieved facts.</p></div>`;
    return;
  }
  $('#inspector-turn').textContent = `Reply ${id + 1}${view.run_id ? ` · run ${view.run_id}` : ''}${view.tool_mode ? ` · tools: ${view.tool_mode}` : ''}`;
  const parts = [];
  let d = 0;
  const next = () => (d += 70);
  for (const a of view.service_alerts || []) {
    parts.push(`<div class="alert"><span>⚠</span><div><b>${escapeHtml(a.service_name)} unavailable · <code>${escapeHtml(a.code)}</code></b>${escapeHtml(a.message)}</div></div>`);
  }
  parts.push(view.prediction?.length
    ? view.prediction.map((p, i) => section('s-ml', 'ML', view.prediction.length > 1 ? `Model estimate ${i + 1}${i ? ' (hypothetical)' : ''}` : 'Model estimate', 'predict_credit_risk', predictionBody(p, i), next())).join('')
    : section('s-ml empty', 'ML', 'Model estimate', 'predict_credit_risk', 'No model estimate in this reply.', next()));
  parts.push(view.rag_evidence?.length
    ? view.rag_evidence.map((r, i) => section('s-rag', 'RAG', 'Retrieved policy passages', 'ChromaDB', ragBody(r, `${id}-${i}`), next())).join('')
    : section('s-rag empty', 'RAG', 'Retrieved policy passages', 'ChromaDB', 'No document passages were retrieved for this reply.', next()));
  parts.push(view.graph_facts?.length
    ? view.graph_facts.map((g) => section('s-neo', 'KG', 'Lending-policy graph facts', 'Neo4j', graphBody(g), next())).join('')
    : section('s-neo empty', 'KG', 'Lending-policy graph facts', 'Neo4j', 'No graph facts were queried for this reply.', next()));
  if (view.tool_errors?.length) {
    parts.push(section('s-err', '!', 'Tool errors', 'tool output', `<ul class="lim-list">${view.tool_errors.map((e) =>
      `<li><b>${escapeHtml(e.tool_title)}</b> <code>${escapeHtml(e.code)}</code> — ${escapeHtml(e.message)}${e.detail ? `<br><span class="muted">${escapeHtml(e.detail)}</span>` : ''}${e.missing.length ? `<br><span class="muted">Missing: ${e.missing.map(escapeHtml).join(', ')}</span>` : ''}</li>`).join('')}</ul>`, next()));
  }
  if (view.limitations?.length) {
    parts.push(section('s-lim', 'i', 'Notes on this reply', 'agent', `<ul class="lim-list">${view.limitations.map((l) => `<li>${escapeHtml(l)}</li>`).join('')}</ul>`, next()));
  }
  parts.push(section('s-iter', '↻', `Iteration summary · ${view.cycles || 0}/${S.config?.max_cycles || 5} cycles`, 'action log', iterBody(view.iteration_summary || []), next()));
  body.innerHTML = parts.join('');
  setTimeout(() => $$('.section.fresh', body).forEach((s) => s.classList.remove('fresh')), d + 800);
  body.scrollTop = 0;
  animateGauges(body);
  $$('[data-expand]', body).forEach((b) => b.addEventListener('click', () => {
    const t = document.getElementById(b.dataset.expand);
    t.classList.toggle('open');
    b.textContent = t.classList.contains('open') ? 'Collapse' : 'Show full passage';
  }));
  $$('[data-open-graph]', body).forEach((b) => b.addEventListener('click', () => switchView('graph')));
}

// --------------------------------------------------------------------------- scenario lab
function buildScenarioForms() {
  const fields = S.config?.fields || [];
  buildFields($('#baseline-form'), fields, { prefix: 'bl' });
  buildFields($('#changes-form'), fields, { prefix: 'ch', toggles: true });
}

function fillScenarioExample() {
  const base = { person_income: '45000', person_emp_length: '3', loan_amnt: '12000', loan_int_rate: '13.5',
    cb_person_cred_hist_length: '4', person_home_ownership: 'RENT', loan_intent: 'EDUCATION', cb_person_default_on_file: 'N' };
  for (const [k, v] of Object.entries(base)) $(`#bl-${k}`).value = v;
  const wrap = $('#changes-form .field[data-field="loan_amnt"]');
  const cb = wrap.querySelector('[data-toggle]');
  if (!cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); }
  $('#ch-loan_amnt').value = '8000';
}

async function runScenario() {
  if (S.busy) { toast('The assistant is busy, try again in a moment.'); return; }
  const fields = S.config.fields;
  $('#scenario-error').textContent = '';
  const base = readFields($('#baseline-form'), fields);
  const ch = readFields($('#changes-form'), fields, { onlyEnabled: true });
  if (!base.ok || !ch.ok) return;
  if (!Object.keys(ch.values).length) { $('#scenario-error').textContent = 'Tick at least one field to change for the hypothetical scenario.'; return; }
  S.busy = true;
  scene.setThinking(true);
  const btn = $('#run-scenario');
  btn.disabled = true; btn.textContent = 'Running two agent calls…';
  const holder = document.createElement('div');
  holder.className = 'panel compare';
  holder.innerHTML = '<div class="thinking"><span class="orb"></span><div><b>Running the baseline and the hypothetical through the agent…</b><div class="muted small">Two separate agent conversations, so the estimates cannot influence each other.</div></div></div>';
  $('#scenario-results').prepend(holder);
  try {
    const data = await api('/api/scenario', { method: 'POST', body: { session_id: S.sessionId, baseline: base.values, changes: ch.values } });
    if (data.session) S.session = data.session;
    holder.replaceWith(renderComparison(data));
    for (const v of [data.baseline, data.scenario]) scene.replay(v.iteration_summary || []);
  } catch (e) {
    holder.remove();
    if (e.status === 422) {
      $('#scenario-error').textContent = e.message;
      applyServerErrors($('#baseline-form'), e.data?.errors?.baseline);
      applyServerErrors($('#changes-form'), e.data?.errors?.changes);
    } else {
      $('#scenario-error').textContent = e.message;
    }
  } finally {
    S.busy = false;
    scene.setThinking(false);
    btn.disabled = false; btn.textContent = 'Compare through the agent';
  }
}

function renderComparison(data) {
  const el = document.createElement('div');
  el.className = 'panel compare';
  const col = (label, v, hypo) => {
    const p = (v.prediction || []).slice(-1)[0];
    const match = v.inputs_match_request;
    const body = v.ok === false
      ? `<div class="alert"><span>⚠</span><div><b>Recoverable error</b>${escapeHtml(v.response)}</div></div>`
      : p ? predictionBody(p, label) : `<p class="muted">The agent did not return a model estimate. ${v.kind === 'question' ? 'It asked for more information.' : ''}</p>`;
    return `<div class="compare-col"><h3>${label}${hypo ? ' <span class="hypo">Hypothetical</span>' : ''}</h3>${body}
      ${match === false ? '<p class="not-decision">Warning: the inputs the model used differ from the requested values.</p>' : match ? '<p class="muted small">✓ Model inputs match the requested values (from tool output).</p>' : ''}
      <details class="sent-as"><summary>Agent answer</summary><div class="msg-body">${md(v.response)}</div></details></div>`;
  };
  const pb = (data.baseline.prediction || []).slice(-1)[0]?.default_probability;
  const ps = (data.scenario.prediction || []).slice(-1)[0]?.default_probability;
  const delta = (pb != null && ps != null) ? (ps - pb) * 100 : null;
  const rows = data.changed_fields.map((d) => `<tr><td>${escapeHtml(d.label)} <code>${d.field}</code></td><td>${escapeHtml(d.baseline)}</td><td class="changed">${escapeHtml(d.scenario)}</td></tr>`).join('');
  el.innerHTML = `<div class="panel-head" style="padding:0 0 12px;border:0"><h2>Scenario comparison</h2><span class="muted small">${new Date().toLocaleTimeString()}</span></div>
    ${delta != null ? `<div class="delta-row"><div><div class="estimate-label">Change in estimated default probability</div><div class="delta">${delta >= 0 ? '+' : ''}${delta.toFixed(1)} pp</div></div></div>` : ''}
    <div class="compare-cols">${col('Baseline', data.baseline, false)}${col('Scenario', data.scenario, true)}</div>
    <h3 style="margin:16px 0 6px">Changed fields (auditable)</h3>
    <table class="diff-table"><thead><tr><th>Field</th><th>Baseline</th><th>Scenario</th></tr></thead><tbody>${rows}</tbody></table>
    <details class="audit"><summary>Exact inputs and messages sent to the agent</summary>
      <pre>${escapeHtml(JSON.stringify({ baseline_input: data.baseline_input, scenario_input: data.scenario_input }, null, 2))}</pre>
      <pre>${escapeHtml(data.baseline.sent_message || '')}</pre><pre>${escapeHtml(data.scenario.sent_message || '')}</pre></details>`;
  requestAnimationFrame(() => animateGauges(el));
  return el;
}

// --------------------------------------------------------------------------- graph
function collectGraph(view) {
  let added = false;
  for (const g of view.graph_facts || []) {
    for (const e of g.entities || []) if (!S.graphFacts.entities.some((x) => x.id === e.id)) { S.graphFacts.entities.push(e); added = true; }
    for (const r of g.relationships || []) {
      if (!S.graphFacts.relationships.some((x) => x.source === r.source && x.type === r.type && x.target === r.target)) { S.graphFacts.relationships.push(r); added = true; }
    }
  }
  if (added && graph) graph.setData(S.graphFacts.entities, S.graphFacts.relationships);
  if (added) updateGraphChrome();
}

function enterGraph() {
  if (!graph) {
    graph = new GraphView($('#graph-stage'), { onSelect: showNodeDetails, reducedMotion });
    if (!graph.ok) { $('#graph-empty').innerHTML = '<p>WebGL is not available in this browser, so the 3D graph cannot be drawn.</p>'; return; }
    graph.setData(S.graphFacts.entities, S.graphFacts.relationships);
    $('#graph-legend').innerHTML = Object.values(LABEL_STYLE).map((s) => `<span><i style="background:${s.css}"></i>${s.name}</span>`).join('');
  }
  graph.start();
  updateGraphChrome();
}

function updateGraphChrome() {
  const n = S.graphFacts.entities.length, e = S.graphFacts.relationships.length;
  $('#graph-counts').textContent = `${n} nodes · ${e} links`;
  $('#graph-empty').hidden = n > 0;
}

function showNodeDetails(info) {
  const el = $('#graph-details');
  if (!info) { el.innerHTML = '<p class="muted">Click a node to see its relationships.</p>'; return; }
  const { node, outgoing, incoming } = info;
  const style = LABEL_STYLE[node.label] || {};
  const rel = (list, dir) => list.map((r) => `<div class="rel">${dir === 'out' ? '→' : '←'} <code>${escapeHtml(r.type)}</code> ${escapeHtml(r.other?.name || r.other?.id || '')}</div>`).join('');
  el.innerHTML = `<p class="small muted" style="margin:0 0 4px"><span class="sw" style="background:${style.css}"></span>${escapeHtml(style.name || node.label)}</p>
    <h4>${escapeHtml(node.name || node.id)}</h4><p class="muted"><code>${escapeHtml(node.id)}</code></p>
    <p>${escapeHtml(node.description || '')}</p>
    ${outgoing.length ? `<p class="small muted" style="margin:10px 0 2px">Outgoing</p>${rel(outgoing, 'out')}` : ''}
    ${incoming.length ? `<p class="small muted" style="margin:10px 0 2px">Incoming</p>${rel(incoming, 'in')}` : ''}`;
}

async function askGraphOverview() {
  const prompt = S.config?.graph_overview_prompt || 'How are products, conditions, documents, and policies connected?';
  $('#graph-ask').disabled = true;
  $('#graph-ask').textContent = 'Asking the agent…';
  await sendChat('/api/chat', { message: prompt }, { text: prompt, type: 'message' });
  $('#graph-ask').disabled = false;
  $('#graph-ask').textContent = 'Ask the agent to map the graph';
  if (!S.graphFacts.entities.length) toast('The agent did not return graph facts. Check the Neo4j status in the System view.', 'err');
}

// --------------------------------------------------------------------------- health
async function refreshHealth(force = false) {
  try {
    S.health = await api(`/api/health${force ? '?force=true' : ''}`);
  } catch {
    S.health = null;
  }
  const lights = $('#status-lights');
  const items = [['llm', 'LLM'], ['chromadb', 'Chroma'], ['neo4j', 'Neo4j'], ['ml_model', 'Model']];
  lights.innerHTML = items.map(([k, label]) => {
    const st = S.health?.[k]?.status || 'down';
    return `<button class="light ${st}" data-k="${k}" title="${escapeHtml(S.health?.[k]?.detail || 'UI server unreachable')}"><i></i><span>${label}</span></button>`;
  }).join('');
  $$('.light', lights).forEach((b) => b.addEventListener('click', () => switchView('system')));
  if (S.view === 'system') renderSystem(false);
}

function renderSystem(fetch = true) {
  if (fetch) { refreshHealth(true); }
  const h = S.health;
  const names = { agent: 'LangGraph agent', llm: 'Language model (Ollama)', chromadb: 'ChromaDB store', neo4j: 'Neo4j graph', ml_model: 'ML model file' };
  const cards = Object.entries(names).map(([k, n]) => {
    const s = h?.[k] || { status: 'down', detail: 'UI server unreachable.' };
    const extra = k === 'llm' && s.model ? `<div class="detail mono">model: ${escapeHtml(s.model)} · embed: ${escapeHtml(s.embed_model)}</div>` : '';
    return `<div class="svc ${s.status}"><div class="name">${n}<span class="pill ${s.status}">${s.status}</span></div><div class="detail">${escapeHtml(s.detail)}</div>${extra}</div>`;
  }).join('');
  const s = S.session || {};
  $('#system').innerHTML = `
    <div class="panel span-12"><div class="panel-head"><h2>Service status</h2><button class="btn btn-ghost btn-sm" id="recheck">Re-check now</button></div>
      <div class="svc-grid">${cards}</div>
      <p class="muted small panel-pad" style="padding-top:0">If a service is down, the assistant still answers with a recoverable message and shows which part could not be retrieved. Nothing crashes.</p></div>
    <div class="panel"><div class="panel-head"><h2>Integration contract (Member 4 → Member 5)</h2><span class="muted small">ui/agent_client.py</span></div>
      <pre class="code">from agent.graph import run_agent

result = run_agent(user_text, conversation_state)
# result = {response, state, iteration_count,
#           action_log, missing_fields}

# clarification turn: pass the saved state back
result2 = run_agent(answer_text, result["state"])</pre>
      <p class="muted small panel-pad" style="padding-top:0">The UI never imports <code>tools.*</code>. Model estimates, passages and graph facts are read from <code>result["state"]["tool_results"]</code>; the iteration summary from <code>result["action_log"]</code>.</p></div>
    <div class="panel"><div class="panel-head"><h2>This session</h2><span class="mono small muted">${escapeHtml((s.session_id || '').slice(0, 12))}</span></div>
      <div class="panel-pad"><table class="kv"><tbody>
        <tr><td>Agent turns</td><td>${s.turn_count ?? 0}</td></tr>
        <tr><td>Messages in saved state</td><td>${s.message_count ?? 0}</td></tr>
        <tr><td>Fields the agent is waiting for</td><td>${(s.pending_fields || []).join(', ') || '—'}</td></tr>
        <tr><td>Scenario comparisons</td><td>${s.scenario_count ?? 0}</td></tr></tbody></table>
        <div class="row gap-s" style="margin-top:12px"><button class="btn btn-sm" data-exp="md">Export report (.md)</button><button class="btn btn-sm" data-exp="json">Export (.json)</button><button class="btn btn-ghost btn-sm" id="sys-new">New conversation</button></div></div></div>
    <div class="panel span-12"><div class="panel-head"><h2>Launch</h2><span class="muted small">see docs/ui_README.md</span></div>
      <pre class="code">.venv\\Scripts\\Activate.ps1
python app.py                      # UI on http://127.0.0.1:8501
python -m knowledge_graph.seed_graph   # once, after Neo4j starts
pytest tests/test_ui_smoke.py -v</pre></div>`;
  $('#recheck').addEventListener('click', () => refreshHealth(true).then(() => toast('Service status refreshed.')));
  $$('[data-exp]', $('#system')).forEach((b) => b.addEventListener('click', () => exportReport(b.dataset.exp)));
  $('#sys-new').addEventListener('click', newConversation);
}

// --------------------------------------------------------------------------- insights
async function loadInsights() {
  if (S.insightsLoaded) return;
  const root = $('#insights');
  let data;
  try { data = await api('/api/insights'); } catch (e) { root.innerHTML = `<div class="alert">${escapeHtml(e.message)}</div>`; return; }
  S.insightsLoaded = true;
  const ds = data.dataset || {}, mc = data.model_card, gs = data.graph_schema || {}, corpus = Array.isArray(data.corpus) ? data.corpus : [];
  const pct = (v) => `${(v * 100).toFixed(1)}%`;
  const money = (v) => v?.toLocaleString(undefined, { maximumFractionDigits: 0 });
  root.innerHTML = `
    <div class="panel span-12"><div class="panel-head"><h2>How the pieces connect</h2><span class="muted small">one agent, three tools, at most 5 cycles</span></div>
      <div class="arch">${archSvg()}</div></div>
    <div class="panel span-12"><div class="panel-head"><h2>ML dataset</h2><span class="muted small">${escapeHtml(ds.source || '')}</span></div>
      ${ds.error ? `<p class="panel-pad muted">${escapeHtml(ds.error)}</p>` : `<div class="tiles">
        <div class="tile"><div class="v">${ds.rows?.toLocaleString()}</div><div class="l">simulated loan applicants</div></div>
        <div class="tile"><div class="v">${pct(ds.default_rate)}</div><div class="l">defaulted (loan_status = 1)</div></div>
        <div class="tile"><div class="v">${money(ds.median_income)}</div><div class="l">median yearly income</div></div>
        <div class="tile"><div class="v">${money(ds.median_loan)}</div><div class="l">median loan amount</div></div></div>`}</div>
    ${ds.error ? '' : `
    <div class="panel"><div class="panel-head"><h2>Default rate by loan purpose</h2></div><div class="chart" id="c-intent"></div>${tableView(ds.by_intent, cols())}</div>
    <div class="panel"><div class="panel-head"><h2>Default rate by home ownership</h2></div><div class="chart" id="c-home"></div>${tableView(ds.by_home_ownership, cols())}</div>
    <div class="panel"><div class="panel-head"><h2>Default rate by loan as % of income</h2></div><div class="chart" id="c-lpi"></div>${tableView(ds.by_loan_percent_income, cols())}</div>
    <div class="panel"><div class="panel-head"><h2>Default rate by interest rate</h2></div><div class="chart" id="c-rate"></div>${tableView(ds.by_interest_rate, cols())}</div>`}
    <div class="panel span-8"><div class="panel-head"><h2>Model evaluation (20% test set)</h2><span class="muted small">${escapeHtml(mc.source)}</span></div>
      <div class="legend"><span><i style="background:#0ea5c6"></i>${escapeHtml(mc.baseline_name)} (baseline)</span><span><i style="background:#8b5cf6"></i>XGBoost (saved model)</span></div>
      <div class="chart" id="c-metrics"></div>${tableView(mc.metrics, [{ key: 'metric', label: 'Metric' }, { key: 'baseline', label: mc.baseline_name }, { key: 'xgboost', label: 'XGBoost' }])}</div>
    <div class="panel span-4"><div class="panel-head"><h2>Model card</h2></div><div class="panel-pad small">
      <p><b>Model:</b> ${escapeHtml(mc.model)}</p><p><b>Target:</b> ${escapeHtml(mc.target)}</p>
      <p><b>Excluded:</b> ${mc.excluded_features.map((f) => `<code>${escapeHtml(f.name)}</code> (${escapeHtml(f.reason)})`).join(', ')}</p>
      <p><b>Data:</b> ${escapeHtml(mc.dataset_credit)}</p><ul class="lim-list">${mc.limitations.map((l) => `<li>${escapeHtml(l)}</li>`).join('')}</ul></div></div>
    <div class="panel span-8"><div class="panel-head"><h2>Policy document corpus (ChromaDB)</h2><span class="muted small">rag/source_register.csv</span></div>
      <div class="table-wrap"><table class="table"><thead><tr><th>ID</th><th>Title</th><th>Type</th><th>Version</th><th>File</th></tr></thead><tbody>${
        corpus.map((r) => `<tr><td class="mono">${escapeHtml(r.source_id)}</td><td><a href="${escapeHtml(r.origin)}" target="_blank" rel="noopener noreferrer">${escapeHtml(r.title)}</a></td><td>${escapeHtml(r.document_type)}</td><td>${escapeHtml(r.version_date)}</td><td>${r.present ? '✓' : '✗ missing'}</td></tr>`).join('')
      }</tbody></table></div><p class="chart-src">Catalogue of the indexed articles. Citations in answers come only from the passages the search tool returned.</p></div>
    <div class="panel span-4"><div class="panel-head"><h2>Policy graph schema (Neo4j)</h2><span class="muted small">${escapeHtml(gs.source || '')}</span></div><div class="panel-pad small">
      ${gs.error ? escapeHtml(gs.error) : `<p><b>${gs.node_total}</b> nodes · <b>${gs.edge_total}</b> relationships</p>
      <table class="kv"><tbody>${gs.labels.map((l) => `<tr><td><span class="sw" style="background:${(LABEL_STYLE[l.label] || {}).css}"></span>${escapeHtml(l.label)}</td><td>${l.count}</td></tr>`).join('')}
      ${gs.relationships.map((r) => `<tr><td><code>${escapeHtml(r.type)}</code></td><td>${r.count}</td></tr>`).join('')}</tbody></table>`}</div></div>`;
  if (!ds.error) {
    hbar($('#c-intent'), ds.by_intent, { note: 'Default rate by loan purpose' });
    hbar($('#c-home'), ds.by_home_ownership, { note: 'Default rate by home ownership' });
    hbar($('#c-lpi'), ds.by_loan_percent_income, { note: 'Default rate by loan-to-income band' });
    hbar($('#c-rate'), ds.by_interest_rate, { note: 'Default rate by interest-rate band' });
  }
  groupedHbar($('#c-metrics'), mc.metrics, [
    { key: 'baseline', name: mc.baseline_name, color: '#0ea5c6' },
    { key: 'xgboost', name: 'XGBoost', color: '#8b5cf6' },
  ]);
  animIn('#insights .panel', { y: 30, opacity: 0 }, { y: 0, opacity: 1, duration: 0.6, stagger: 0.05, ease: 'power3.out' });

  function cols() {
    return [{ key: 'group', label: 'Group' }, { key: 'default_rate', label: 'Default rate', fmt: pct }, { key: 'count', label: 'Loans', fmt: (v) => v.toLocaleString() }];
  }
}

function archSvg() {
  const box = (x, y, w, h, title, sub, color) => `<g><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="rgba(13,19,38,.85)" stroke="${color}" stroke-width="1.5"/>
    <text x="${x + w / 2}" y="${y + h / 2 - 3}" text-anchor="middle" font-size="13" font-weight="650" fill="#e8ecff">${title}</text>
    <text x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="10.5" fill="#a7b0d6">${sub}</text></g>`;
  const arrow = (x1, y1, x2, y2, label = '') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#7680a8" stroke-width="1.5" marker-end="url(#ah)"/>${label ? `<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2 - 10}" text-anchor="middle" font-size="10" fill="#a7b0d6">${label}</text>` : ''}`;
  return `<svg viewBox="0 0 980 250" role="img" aria-label="Architecture: browser UI calls run_agent; the LangGraph agent chooses between the ML model, ChromaDB and Neo4j for up to five cycles and returns a grounded response.">
    <defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#7680a8"/></marker></defs>
    ${box(10, 95, 150, 60, 'Browser UI', 'three.js · forms · evidence', '#7c6cff')}
    ${box(215, 95, 150, 60, 'app.py (FastAPI)', 'validate · session state', '#7c6cff')}
    ${box(420, 80, 190, 90, 'LangGraph agent', 'plan → decide → tool / ask / final', '#c7d2fe')}
    ${box(680, 10, 280, 56, 'predict_credit_risk', 'XGBoost · ml/credit_risk_model.joblib', '#8b5cf6')}
    ${box(680, 97, 280, 56, 'search_lending_docs', 'ChromaDB · 8 public lending PDFs', '#0ea5c6')}
    ${box(680, 184, 280, 56, 'query_lending_graph', 'Neo4j · lending products & policies', '#10b981')}
    ${arrow(160, 125, 213, 125)}${arrow(365, 125, 418, 125, 'run_agent')}
    ${arrow(610, 105, 678, 40)}${arrow(610, 125, 678, 125)}${arrow(610, 145, 678, 210)}
    <text x="515" y="196" text-anchor="middle" font-size="10.5" fill="#a7b0d6">max 5 decision cycles · structured action log</text></svg>`;
}

boot();
