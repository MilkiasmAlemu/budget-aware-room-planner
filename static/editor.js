import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const el = id => document.getElementById(id);
const setup = el('questionnaire');
const viewport = el('viewport');
const selection = el('selection');
const revisionForm = el('revision');

let state;
let catalog;
let facts;
let busy = false;
let dragStart;
let clickStart;
let history = [];
let historyIndex = -1;
let historyMove;
let highlightedGroup;
let freeDrag;
let invalidPreview = false;

const scene = new THREE.Scene();
scene.background = new THREE.Color('#e6ede8');
const camera = new THREE.PerspectiveCamera(42, 1, .05, 150);
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true });
} catch (error) {
  viewport.textContent = 'WebGL could not start. Use a browser with WebGL enabled.';
}
if (renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  viewport.append(renderer.domElement);
}
const canvas = renderer?.domElement ?? viewport;
const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.dampingFactor = .08;
orbit.maxPolarAngle = Math.PI / 2 - .04;
scene.add(new THREE.HemisphereLight(0xffffff, 0x86958d, 2));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(4, 10, 6);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
scene.add(sun);

const contents = new THREE.Group();
const furniture = new Map();
scene.add(contents);

function status(message, kind = '') {
  el('status').textContent = message;
  const dot = el('status-dot');
  dot.className = kind;
}

function box(parent, width, height, depth, x, y, z, color, options = {}) {
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(width, height, depth),
    new THREE.MeshStandardMaterial({
      color,
      roughness: options.roughness ?? .72,
      metalness: options.metalness ?? 0,
    }),
  );
  mesh.position.set(x, y, z);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  parent.add(mesh);
  return mesh;
}

function catalogFor(item) {
  const legacy = {
    bed: { width: 1, depth: 2, height: .55, price: 270, color: '#647fac', render: 'bed' },
    desk: { width: 1.2, depth: .6, height: .75, price: 140, color: '#bd8658', render: 'desk' },
    chair: { width: .5, depth: .5, height: .85, price: 65, color: '#758e73', render: 'chair' },
    dresser: { width: .9, depth: .45, height: 1, price: 175, color: '#b19b83', render: 'dresser' },
    sofa: { width: 1.8, depth: .85, height: .8, price: 320, color: '#a4828f', render: 'sofa' },
    table: { width: .8, depth: .6, height: .45, price: 80, color: '#cfaa67', render: 'table' },
  };
  let spec = item.catalog_id && catalog[item.catalog_id]
    ? catalog[item.catalog_id]
    : catalogForFallback(item.kind);
  if (!spec) spec = legacy[item.kind] || legacy.table;
  spec = { ...spec };
  if (item.width != null) spec.width = item.width;
  if (item.depth != null) spec.depth = item.depth;
  if (item.height != null) spec.height = item.height;
  if (item.price != null) spec.price = item.price;
  if (item.render) spec.render = item.render;
  return spec;
}

function catalogForFallback(kind) {
  const match = Object.values(catalog).find(item => item.category === kind);
  return match || null;
}

function makeFurniture(spec, kind) {
  const group = new THREE.Group();
  const render = spec.render || kind;
  if (render === 'bed') {
    box(group, spec.width, .16, spec.depth, 0, .12, 0, '#8b735e');
    box(group, spec.width * .92, spec.height - .16, spec.depth * .92, 0, spec.height / 2, 0, '#dbe1dc');
    box(group, spec.width * .42, .08, .42, -spec.width * .22, spec.height + .07, -spec.depth * .28, '#f7f4ed');
    box(group, spec.width * .42, .08, .42, spec.width * .22, spec.height + .07, -spec.depth * .28, '#f7f4ed');
  } else if (render === 'desk' || render === 'table') {
    box(group, spec.width, .09, spec.depth, 0, spec.height, 0, spec.color);
    for (const x of [-spec.width * .42, spec.width * .42]) {
      for (const z of [-spec.depth * .38, spec.depth * .38]) {
        box(group, .06, spec.height, .06, x, spec.height / 2, z, '#6f5a49');
      }
    }
  } else if (render === 'chair') {
    box(group, spec.width, .12, spec.depth, 0, spec.height * .55, 0, spec.color);
    box(group, spec.width, spec.height * .4, .09, 0, spec.height * .76, spec.depth * .42, spec.color);
    for (const x of [-spec.width * .38, spec.width * .38]) {
      for (const z of [-spec.depth * .38, spec.depth * .38]) {
        box(group, .05, spec.height * .55, .05, x, spec.height * .275, z, '#5d665e');
      }
    }
  } else if (render === 'dresser') {
    box(group, spec.width, spec.height, spec.depth, 0, spec.height / 2, 0, spec.color);
    for (let row = 0; row < 3; row++) {
      box(group, spec.width * .88, spec.height * .27, .025, 0, spec.height * (.24 + row * .26), -spec.depth / 2 - .01, '#8f806e');
    }
  } else if (render === 'sofa') {
    box(group, spec.width, .25, spec.depth * .72, 0, spec.height * .35, spec.depth * .08, spec.color);
    box(group, spec.width * .9, .45, .18, 0, spec.height * .72, spec.depth * .38, spec.color);
    box(group, spec.width * .18, spec.height * .65, spec.depth * .75, -spec.width * .43, spec.height * .45, 0, spec.color);
    box(group, spec.width * .18, spec.height * .65, spec.depth * .75, spec.width * .43, spec.height * .45, 0, spec.color);
  } else if (render === 'lamp') {
    box(group, spec.width * .8, .06, spec.depth * .8, 0, .03, 0, '#7a806f');
    box(group, .04, spec.height - .12, .04, 0, (spec.height - .12) / 2 + .06, 0, '#777d78');
    box(group, spec.width, spec.height * .18, spec.depth, 0, spec.height * .88, 0, spec.color);
  } else if (render === 'cabinet') {
    box(group, spec.width, spec.height, spec.depth, 0, spec.height / 2, 0, spec.color);
    for (let y = spec.height * .25; y < spec.height; y += spec.height * .25) {
      box(group, spec.width * .9, .02, .02, 0, y, -spec.depth / 2 - .01, '#747a72');
    }
  } else {
    box(group, spec.width, spec.height, spec.depth, 0, spec.height / 2, 0, spec.color);
  }
  return group;
}

function draw(focusId) {
  contents.traverse(object => {
    object.geometry?.dispose();
    object.material?.dispose();
  });
  contents.clear();
  furniture.clear();

  const { width, depth, height = 2.7 } = state.room;
  const floor = box(contents, width, .08, depth, width / 2, -.04, depth / 2, '#d7c7af');
  floor.receiveShadow = true;
  const gridPoints = [];
  for (let x = .5; x < width; x += .5) {
    gridPoints.push(new THREE.Vector3(x, .012, 0), new THREE.Vector3(x, .012, depth));
  }
  for (let z = .5; z < depth; z += .5) {
    gridPoints.push(new THREE.Vector3(0, .012, z), new THREE.Vector3(width, .012, z));
  }
  contents.add(new THREE.LineSegments(
    new THREE.BufferGeometry().setFromPoints(gridPoints),
    new THREE.LineBasicMaterial({ color: '#b5aa96', transparent: true, opacity: .38 }),
  ));
  box(contents, width, height, .055, width / 2, height / 2, -.027, '#f2efe4');
  box(contents, .055, height, depth, -.027, height / 2, depth / 2, '#f2efe4');
  box(contents, .06, height, depth, width + .027, height / 2, depth / 2, '#eceadf');

  const windowWidth = Math.min(1.5, width * .55);
  box(contents, windowWidth, .5, .035, width / 2, 1.02, .02, '#78b6d1', { metalness: .05 });

  for (const item of state.items) {
    const spec = catalogFor(item);
    const group = makeFurniture(spec, item.kind);
    group.userData.itemId = item.id;
    group.position.set(item.x, 0, item.z);
    group.rotation.y = THREE.MathUtils.degToRad(item.yaw);

    contents.add(group);
    furniture.set(item.id, group);
  }

  const issues = facts?.issues;
  const flagged = new Set([...(issues?.outside ?? []), ...(issues?.too_tall ?? []),
    ...(issues?.overlaps ?? []).flat()]);
  for (const id of flagged) {
    const item = state.items.find(entry => entry.id === id);
    const group = furniture.get(id);
    if (!item || !group) continue;
    const spec = catalogFor(item);
    const outline = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(spec.width + .04, spec.height + .04, spec.depth + .04)),
      new THREE.LineBasicMaterial({ color: '#e0302f' }),
    );
    outline.position.y = spec.height / 2;
    group.add(outline);
  }

  const previous = focusId ?? selection.value;
  selection.replaceChildren(new Option('None', ''));
  for (const item of state.items) {
    selection.add(new Option(`${item.name || item.kind} #${item.id}`, item.id));
  }
  selection.value = furniture.has(Number(previous)) ? previous : '';
  updateControls();
  updateHighlight();
}

function fitCamera(top = false) {
  const { width, depth, height = 2.7 } = state.room;
  const distance = Math.max(width, depth, height) * 1.55;
  orbit.target.set(width / 2, 0, depth / 2);
  if (top) {
    camera.position.set(width / 2, distance, depth / 2);
    camera.up.set(0, 0, -1);
  } else {
    camera.position.set(width / 2 + distance * .55, distance * .72, depth / 2 + distance * .8);
    camera.up.set(0, 1, 0);
  }
  orbit.update();
  el('top-view').classList.toggle('active', top);
  el('perspective').classList.toggle('active', !top);
}

new ResizeObserver(() => {
  camera.aspect = viewport.clientWidth / Math.max(1, viewport.clientHeight);
  camera.updateProjectionMatrix();
  renderer?.setSize(viewport.clientWidth, viewport.clientHeight);
}).observe(viewport);
renderer?.setAnimationLoop(() => renderer.render(scene, camera));

function selectedItem() {
  return state?.items.find(item => item.id === Number(selection.value));
}

function updateHighlight(invalid = false) {
  if (highlightedGroup) {
    highlightedGroup.parent?.remove(highlightedGroup);
    highlightedGroup.geometry.dispose();
    highlightedGroup.material.dispose();
    highlightedGroup = undefined;
  }
  const item = selectedItem();
  const group = item && furniture.get(item.id);
  if (!item || !group) return;
  const spec = catalogFor(item);
  const width = item.yaw === 90 || item.yaw === 270 ? spec.depth : spec.width;
  const depth = item.yaw === 90 || item.yaw === 270 ? spec.width : spec.depth;
  highlightedGroup = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(width + .06, spec.height + .06, depth + .06)),
    new THREE.LineBasicMaterial({ color: invalid ? '#c34f4f' : '#eff6c8' }),
  );
  highlightedGroup.position.y = spec.height / 2;
  group.add(highlightedGroup);
}

function updateControls() {
  const item = selectedItem();
  for (const id of ['rotate', 'duplicate', 'delete']) el(id).disabled = busy || !item;
  el('undo').disabled = busy || historyIndex <= 0;
  el('redo').disabled = busy || historyIndex >= history.length - 1;
  el('generate').hidden = Boolean(state?.items.length);
  el('save-room').hidden = !state?.items.length;
  el('generate').hidden = Boolean(state?.items.length);
  el('new-room').hidden = !state?.revision;
  el('new-room').disabled = busy;
  selection.disabled = busy;
  for (const input of setup.elements) input.disabled = busy;
  for (const input of revisionForm.elements) input.disabled = busy || !state?.items.length;
  document.querySelectorAll('[data-prompt]').forEach(button => button.disabled = busy);

  if (!item) {
    el('inspector').textContent = 'Select furniture to inspect it.';
    el('advanced-properties').hidden = true;
  } else {
    const spec = catalogFor(item);
    el('inspector').innerHTML =
      `<span><strong>${item.name || item.kind}</strong> #${item.id}</span>` +
      `<span>X <strong>${item.x.toFixed(2)} m</strong></span>` +
      `<span>Z <strong>${item.z.toFixed(2)} m</strong></span>` +
      `<span>Yaw <strong>${item.yaw}°</strong></span>` +
      `<span>Size <strong>${spec.width} × ${spec.depth} m</strong></span>` +
      `<span>Price <strong>$${spec.price}</strong></span>`;
    const form = el('item-properties');
    el('advanced-properties').hidden = false;
    form.elements.name.value = item.name || item.kind;
    form.elements.width.value = spec.width;
    form.elements.depth.value = spec.depth;
    form.elements.height.value = spec.height;
    form.elements.price.value = spec.price;
    form.elements.x.value = item.x;
    form.elements.z.value = item.z;
  }
}

function snapshot(payload) {
  const { revision, verified_changes, ...content } = payload.state;
  return JSON.stringify(content);
}

function pushHistory(payload) {
  const snap = snapshot(payload);
  if (historyIndex >= 0 && history[historyIndex] === snap) return;
  history = history.slice(0, historyIndex + 1);
  history.push(snap);
  historyIndex = history.length - 1;
  el('undo').disabled = historyIndex <= 0;
  el('redo').disabled = true;
}

async function restoreHistory(index) {
  if (busy || index < 0 || index >= history.length) return;
  const stateOnly = JSON.parse(history[index]);
  stateOnly.revision = state.revision;
  historyMove = index;
  const success = await request('/api/room/manual-history', 'POST', { revision: state.revision, state: stateOnly },
    'History state restored.', 'Restoring…', true);
  if (!success) historyMove = undefined;
}

el('undo').addEventListener('click', () => restoreHistory(historyIndex - 1));
el('redo').addEventListener('click', () => restoreHistory(historyIndex + 1));

function fillSetup() {
  for (const name of ['width', 'depth', 'height', 'purpose', 'occupants', 'style', 'budget']) {
    setup.elements[name].value = state.room[name];
  }
  setup.elements.strict_budget.checked = Boolean(state.room.strict_budget);
  const list = el('catalog');
  list.replaceChildren();
  const categories = [...new Set(Object.values(catalog).map(item => item.category).filter(Boolean))]
    .sort();
  for (const kind of categories) {
    const variants = Object.entries(catalog).filter(([, item]) => item.category === kind);
    const first = variants[0][1];
    const preference = state.room.preferences.find(entry => entry.kind === kind);
    const mode = !preference ? 'unrestricted' :
      preference.strict && preference.count === 0 ? 'excluded' :
        preference.strict ? 'required' : 'preferred';
    const row = document.createElement('div');
    row.className = 'catalog-row';
    row.innerHTML =
      `<div class="catalog-name">${kind}<small>${variants.length} variant${variants.length === 1 ? '' : 's'} · from $${Math.min(...variants.map(([, item]) => item.price))}</small></div>` +
      `<select name="mode-${kind}" aria-label="${kind} preference">` +
      '<option value="unrestricted">No preference</option>' +
      '<option value="preferred">Preferred</option>' +
      '<option value="required">Required</option>' +
      '<option value="excluded">Exclude</option></select>' +
      `<input type="number" min="1" max="8" step="1" data-step="1" name="count-${kind}" aria-label="${kind} quantity" value="${preference?.count || 1}">`;
    list.append(row);
    row.querySelector(`[name="mode-${kind}"]`).value = mode;
    row.querySelector(`[name="mode-${kind}"]`).addEventListener('change', () => {
      updatePreferenceControls(kind);
      updateSettingsStatus();
    });
    updatePreferenceControls(kind);
  }
  renderCatalogBrowser();
  setup.dataset.saved = JSON.stringify(questionnaire());
  el('settings-state').textContent = 'Saved settings match the saved design.';
  el('settings-state').classList.remove('changed');
}

function updatePreferenceControls(kind) {
  const mode = setup.elements[`mode-${kind}`].value;
  const count = setup.elements[`count-${kind}`];
  const active = mode === 'preferred' || mode === 'required';
  count.disabled = !active;
  count.required = active;
  if (active && !count.value) count.value = '1';
}

function questionnaire() {
  const data = new FormData(setup);
  const preferences = [];
  const categories = [...new Set(Object.values(catalog).map(item => item.category).filter(Boolean))];
  for (const kind of categories) {
    const mode = data.get(`mode-${kind}`);
    if (mode === 'required' || mode === 'preferred') {
      preferences.push({
        kind,
        count: Number(data.get(`count-${kind}`) || 1),
        strict: mode === 'required',
      });
    } else if (mode === 'excluded') {
      preferences.push({ kind, count: 0, strict: true });
    }
  }
  return {
    width: Number(data.get('width')), depth: Number(data.get('depth')),
    height: Number(data.get('height')),
    budget: Number(data.get('budget')), purpose: data.get('purpose'),
    occupants: data.get('occupants'), style: data.get('style'),
    strict_budget: setup.elements.strict_budget.checked,
    preferences,
  };
}

function updateSettingsStatus() {
  if (!state) return;
  const saved = setup.dataset.saved ? JSON.stringify(JSON.parse(setup.dataset.saved)) : '';
  const changed = saved !== JSON.stringify(questionnaire());
  el('settings-state').textContent = changed
    ? 'Unsaved changes — apply them to update the saved design.'
    : 'Saved settings match the saved design.';
  el('settings-state').classList.toggle('changed', changed);
}

function show(payload, populateSetup = false) {
  const oldRoom = state?.room;
  state = payload.state;
  catalog = payload.catalog;
  facts = payload.facts;
  if (populateSetup) fillSetup();
  draw(payload.focus);
  if (!oldRoom || oldRoom.width !== state.room.width || oldRoom.depth !== state.room.depth
      || oldRoom.height !== state.room.height) fitCamera();
  el('total').textContent = `$${payload.total} / $${state.room.budget}`;
  el('remaining').textContent = (facts.remaining_budget < 0 ? `-$${Math.abs(facts.remaining_budget)} over budget` : `$${facts.remaining_budget} remaining`);
  const warnings = [];
  if (facts.remaining_budget < 0) {
    warnings.push(`$${Math.abs(facts.remaining_budget)} over your target budget (advisory).`);
  }
  const overlapPairs = facts.issues?.overlaps ?? [];
  if (overlapPairs.length) {
    const ids = [...new Set(overlapPairs.flat())].sort((x, y) => x - y);
    warnings.push(`${overlapPairs.length} overlap(s) among #${ids.slice(0, 6).join(', #')}${ids.length > 6 ? '…' : ''} (red outlines). Drag apart or ask AI to resolve conflicts.`);
  }
  const outside = facts.issues?.outside ?? [];
  if (outside.length) warnings.push(`Outside the room: #${outside.join(', #')} (red outlines).`);
  const tall = facts.issues?.too_tall ?? [];
  if (tall.length) warnings.push(`Taller than the room: #${tall.join(', #')} (red outlines).`);
  const counts = new Map(Object.entries(facts.counts || {}));
  for (const preference of state.room.preferences) {
    const count = counts.get(preference.kind) || 0;
    if (preference.strict && preference.count === 0 && count > 0) {
      warnings.push(`Your design includes excluded ${preference.kind} furniture.`);
    }
    if (preference.strict && preference.count > count) {
      warnings.push(`Your design is missing ${preference.count - count} required ${preference.kind} item(s).`);
    }
    if (!preference.strict && preference.count > count) {
      warnings.push(`Your design is missing ${preference.count - count} preferred ${preference.kind} item(s).`);
    }
  }
  const warningBox = el('policy-warnings');
  warningBox.replaceChildren();
  const shown = warnings.length > 5 ? [...warnings.slice(0, 5), `…and ${warnings.length - 5} more.`] : warnings;
  for (const warning of shown) {
    const line = document.createElement('div');
    line.className = 'policy-warning';
    line.textContent = warning;
    warningBox.append(line);
  }
  el('room-name').textContent = state.room.purpose || 'Room layout';
  el('room-dimensions').textContent = `${state.room.width} × ${state.room.depth} × ${(state.room.height || 2.7)} m`;
  el('recommendation').textContent = state.recommendation || 'Generate or revise a layout to get a recommendation.';
  el('facts').innerHTML =
    `<div class="fact"><strong>${facts.total}</strong><span>Total cost</span></div>` +
    `<div class="fact"><strong>${facts.remaining_budget}</strong><span>Budget remaining</span></div>` +
    `<div class="fact"><strong>${state.items.length}</strong><span>Furniture pieces</span></div>` +
    `<div class="fact"><strong>${(state.room.height || 2.7).toFixed(2)}</strong><span>Ceiling height (m)</span></div>`;
  const costs = el('cost-breakdown');
  costs.replaceChildren();
  for (const [kind, line] of Object.entries(facts.cost_breakdown)) {
    const row = document.createElement('div');
    row.className = 'cost-line';
    const label = document.createElement('span');
    label.textContent = `${kind} × ${line.count} ($${line.unit_price} each)`;
    const subtotal = document.createElement('strong');
    subtotal.textContent = `$${line.subtotal}`;
    row.append(label, subtotal);
    costs.append(row);
  }
  const verifiedItems = el('verified-items');
  verifiedItems.replaceChildren();
  for (const piece of facts.pieces) {
    const row = document.createElement('div');
    row.className = 'verified-item';
    row.textContent =
      `${piece.kind} #${piece.id} · (${piece.x.toFixed(2)}, ${piece.z.toFixed(2)}) m · ` +
      `${piece.yaw}° · ${piece.width} × ${piece.depth} m · $${piece.price} · ` +
      `${piece.window_distance.toFixed(2)} m from window`;
    verifiedItems.append(row);
  }
  const changes = el('verified-changes');
  changes.replaceChildren();
  for (const change of state.verified_changes) {
    const line = document.createElement('li');
    line.textContent = change;
    changes.append(line);
  }
  if (historyMove !== undefined) {
    historyIndex = historyMove;
    historyMove = undefined;
  } else {
    pushHistory(payload);
  }
  el('undo').disabled = historyIndex <= 0;
  el('redo').disabled = historyIndex >= history.length - 1;
}

function friendlyError(detail) {
  const messages = (Array.isArray(detail) ? detail : [detail]).map(entry =>
    typeof entry === 'string' ? entry : entry?.msg ?? String(entry));
  return messages.map(message => {
    let match = message.match(/^Items (\d+) and (\d+) overlap\.$/);
    if (match) return `Furniture #${match[1]} and #${match[2]} overlap. Move one piece, or undo to restore the previous design.`;
    match = message.match(/^Item (\d+) extends outside the room\.$/);
    if (match) return `Furniture #${match[1]} extends beyond the room. Move it inward or increase the room dimensions.`;
    match = message.match(/^Estimated cost \$(\d+) exceeds the \$(\d+) budget\.$/);
    if (match) return `This layout costs $${match[1]}, above the $${match[2]} budget. Increase the budget or remove/replace furniture.`;
    match = message.match(/^Include at least (\d+) (\w+) item\(s\)\.$/);
    if (match) return `Add at least ${match[1]} ${match[2]} item(s), or change that furniture requirement.`;
    match = message.match(/^Remove unwanted (\w+) furniture\.$/);
    if (match) return `${match[1]} is excluded by the current settings. Remove it or change the preference.`;
    if (message.includes('cannot fit inside this room')) return 'The required furniture cannot fit. Increase the room dimensions or choose a smaller requirement.';
    if (message.includes('No valid space remains')) return `${message} You can move or remove another item first.`;
    if (message.includes('could not produce a valid layout')) {
      const reason = message.split('could not produce a valid layout')[1].replace(/^[:.]\s*/, '');
      return `The AI could not complete this request. ${reason || 'Your saved design is unchanged; try adjusting the room, budget or request.'}`;
    }
    if (message.includes('local model did not respond')) {
      return 'The local AI model is not responding. Check that the model server is running; your saved design is unchanged.';
    }
    if (message.includes('saved layout changed')) {
      return 'Another change was saved while this page was open. Reload the page before trying again.';
    }
    return message;
  }).join(' ');
}

async function request(path, method, body, message, waitMessage = 'Saving…', populateSetup = false) {
  if (busy) return false;
  busy = true;
  updateControls();
  status(waitMessage, 'busy');
  try {
    const options = body === null ? { method } : {
      method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    };
    const response = await fetch(path, options);
    if (!response.ok) {
      const result = await response.json();
      throw new Error(friendlyError(result.detail));
    }
    const payload = await response.json();
    show(payload, populateSetup);
    // green = done, amber = saved with warnings or partially completed, red = failed (nothing saved)
    status(payload.notice || message, ['partial', 'unchanged'].includes(payload.outcome) || payload.facts?.issues?.count ? 'warn' : '');
    return true;
  } catch (error) {
    if (state) draw();
    status(error instanceof TypeError
      ? 'Could not reach the planner server. Check the app connection; your saved design is unchanged.'
      : error.message, 'error');
    return false;
  } finally {
    busy = false;
    updateControls();
  }
}

function edit(item, position, properties = {}) {
  return request(`/api/items/${item.id}`, 'PUT', { revision: state.revision, position, locked: false, ...properties },
    'Edit saved.', 'Saving edit…');
}

function positionOf(item) {
  return { x: item.x, z: item.z, yaw: item.yaw };
}

selection.addEventListener('change', () => {
  updateControls();
  updateHighlight();
});

el('catalog-search').addEventListener('input', renderCatalogBrowser);
el('catalog-category').addEventListener('change', renderCatalogBrowser);

el('item-properties').addEventListener('submit', event => {
  event.preventDefault();
  const item = selectedItem();
  if (!item) return;
  const form = el('item-properties');
  if (!form.reportValidity()) return;
  const position = {
    x: Number(form.elements.x.value),
    z: Number(form.elements.z.value),
    yaw: item.yaw,
  };
  edit(item, position, {
    catalog_id: item.catalog_id,
    name: form.elements.name.value,
    width: Number(form.elements.width.value),
    depth: Number(form.elements.depth.value),
    height: Number(form.elements.height.value),
    price: Number(form.elements.price.value),
  });
});

el('cancel-item-properties').addEventListener('click', () => {
  const item = selectedItem();
  if (!item) return;
  const spec = catalogFor(item);
  const form = el('item-properties');
  form.elements.name.value = item.name || item.kind;
  form.elements.width.value = spec.width;
  form.elements.depth.value = spec.depth;
  form.elements.height.value = spec.height;
  form.elements.price.value = spec.price;
  form.elements.x.value = item.x;
  form.elements.z.value = item.z;
  el('advanced-properties').open = false;
  updateControls();
});

const customDialog = el('custom-furniture-dialog');
el('show-custom').addEventListener('click', () => customDialog.showModal());
el('cancel-custom').addEventListener('click', () => customDialog.close());
el('custom-furniture').addEventListener('submit', async event => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = new FormData(form);
  const success = await request('/api/catalog/custom', 'POST', {
    revision: state.revision,
    name: data.get('name'),
    category: data.get('category'),
    width: Number(data.get('width')),
    depth: Number(data.get('depth')),
    height: Number(data.get('height')),
    price: Number(data.get('price')),
    description: data.get('description'),
    place: true,
  }, 'Custom furniture saved and added.', 'Saving custom furniture…');
  if (success) {
    customDialog.close();
    form.reset();
  }
});
el('rotate').addEventListener('click', () => {
  const item = selectedItem();
  edit(item, { ...positionOf(item), yaw: (item.yaw + 90) % 360 });
});
el('duplicate').addEventListener('click', () => {
  const item = selectedItem();
  if (item) request(`/api/items/${item.id}/duplicate`, 'POST', { revision: state.revision },
    'Furniture duplicated.', 'Duplicating…');
});
el('delete').addEventListener('click', () => {
  const item = selectedItem();
  if (!item) return;
  request(`/api/items/${item.id}?revision=${state.revision}`, 'DELETE', null,
    'Furniture removed.', 'Removing…');
});
function renderCatalogBrowser() {
  const search = el('catalog-search').value.toLowerCase();
  const category = el('catalog-category').value;
  const cards = el('furniture-catalog');
  cards.replaceChildren();
  const categories = [...new Set(Object.values(catalog).map(item => item.category).filter(Boolean))].sort();
  const categorySelect = el('catalog-category');
  const currentCategory = categorySelect.value;
  categorySelect.replaceChildren(new Option('All categories', ''));
  for (const name of categories) categorySelect.add(new Option(name, name));
  categorySelect.value = categories.includes(currentCategory) ? currentCategory : '';
  const entries = Object.entries(catalog).filter(([, item]) => {
    const matchesCategory = !category || item.category === category;
    const haystack = `${item.name || ''} ${item.category || ''} ${item.description || ''}`.toLowerCase();
    return matchesCategory && (!search || haystack.includes(search));
  });
  for (const [id, item] of entries) {
    const card = document.createElement('div');
    card.className = 'catalog-card';
    card.innerHTML = `<div><strong>${item.name || id}</strong><small>${item.category} · ${item.width} × ${item.depth} × ${item.height} m · $${item.price}</small></div>`;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Add';
    button.addEventListener('click', () => request('/api/items', 'POST', {
      revision: state.revision, kind: id,
    }, `${item.name || id} added.`, 'Finding open space…'));
    card.append(button);
    cards.append(card);
  }
  if (!entries.length) cards.textContent = 'No catalog items match this search.';
}

const ray = new THREE.Raycaster();
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

function pointerToFloor(event) {
  const rect = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(
    (event.clientX - rect.left) / rect.width * 2 - 1,
    1 - (event.clientY - rect.top) / rect.height * 2,
  ), camera);
  return ray.ray.intersectPlane(floorPlane, new THREE.Vector3());
}

function previewMovement(item, x, z) {
  const spec = catalogFor(item);
  const width = item.yaw === 90 || item.yaw === 270 ? spec.depth : spec.width;
  const depth = item.yaw === 90 || item.yaw === 270 ? spec.width : spec.depth;
  if (x - width / 2 < -1e-8 || z - depth / 2 < -1e-8
      || x + width / 2 > state.room.width + 1e-8
      || z + depth / 2 > state.room.depth + 1e-8
      || spec.height > state.room.height + 1e-8) {
    return 'The furniture would extend outside the room.';
  }
  for (const other of state.items) {
    if (other.id === item.id) continue;
    const otherSpec = catalogFor(other);
    const otherWidth = other.yaw === 90 || other.yaw === 270 ? otherSpec.depth : otherSpec.width;
    const otherDepth = other.yaw === 90 || other.yaw === 270 ? otherSpec.width : otherSpec.depth;
    const overlapX = Math.min(x + width / 2, other.x + otherWidth / 2)
      - Math.max(x - width / 2, other.x - otherWidth / 2);
    const overlapZ = Math.min(z + depth / 2, other.z + otherDepth / 2)
      - Math.max(z - depth / 2, other.z - otherDepth / 2);
    if (overlapX > 1e-8 && overlapZ > 1e-8) {
      return `This position overlaps furniture #${other.id}.`;
    }
  }
  return '';
}

canvas.addEventListener('pointerdown', event => {
  if (busy || event.button !== 0) return;
  const rect = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(
    (event.clientX - rect.left) / rect.width * 2 - 1,
    1 - (event.clientY - rect.top) / rect.height * 2,
  ), camera);
  const hit = ray.intersectObjects([...furniture.values()], true)[0];
  let group = hit?.object;
  while (group && !group.userData.itemId) group = group.parent;
  if (!group) return;
  const itemId = Number(group.userData.itemId);
  selection.value = itemId;
  updateControls();
  updateHighlight();
  const item = selectedItem();
  const floorHit = pointerToFloor(event);
  if (!item || !floorHit) return;
  freeDrag = {
    item,
    group,
    offsetX: item.x - floorHit.x,
    offsetZ: item.z - floorHit.z,
    originalX: item.x,
    originalZ: item.z,
  };
  orbit.enabled = false;
  viewport.classList.add('dragging');
  canvas.setPointerCapture?.(event.pointerId);
  invalidPreview = false;
});

canvas.addEventListener('pointermove', event => {
  if (!freeDrag || busy) return;
  const floorHit = pointerToFloor(event);
  if (!floorHit) return;
  const spec = catalogFor(freeDrag.item);
  const candidateX = floorHit.x + freeDrag.offsetX;
  const candidateZ = floorHit.z + freeDrag.offsetZ;
  // Keep the whole footprint on the floor when it fits; oversized pieces stay centered-clamped.
  const turned = freeDrag.item.yaw === 90 || freeDrag.item.yaw === 270;
  const halfW = (turned ? spec.depth : spec.width) / 2;
  const halfD = (turned ? spec.width : spec.depth) / 2;
  const clampAxis = (value, half, size) => half * 2 > size ? size / 2 : Math.max(half, Math.min(size - half, value));
  const x = Math.round(clampAxis(candidateX, halfW, state.room.width) * 100) / 100;
  const z = Math.round(clampAxis(candidateZ, halfD, state.room.depth) * 100) / 100;
  freeDrag.group.position.set(x, 0, z);
  invalidPreview = Boolean(previewMovement(freeDrag.item, x, z));
  updateHighlight(invalidPreview);
  const reason = previewMovement(freeDrag.item, x, z);
  status(reason ? `Warning: ${reason} You can still place it here.` : 'Release to place.', reason ? 'error' : 'busy');
});

canvas.addEventListener('pointerup', event => {
  if (!freeDrag) return;
  const drag = freeDrag;
  freeDrag = undefined;
  orbit.enabled = true;
  viewport.classList.remove('dragging');
  invalidPreview = false;
  canvas.releasePointerCapture?.(event.pointerId);
  const position = drag.group.position;
  const x = Math.round(position.x * 100) / 100;
  const z = Math.round(position.z * 100) / 100;
  if (x !== drag.originalX || z !== drag.originalZ) {
    edit(drag.item, { x, z, yaw: drag.item.yaw });
  } else {
    position.set(drag.originalX, 0, drag.originalZ);
    status('Item selected.');
  }
});

canvas.addEventListener('pointercancel', () => {
  if (!freeDrag) return;
  const drag = freeDrag;
  freeDrag = undefined;
  orbit.enabled = true;
  viewport.classList.remove('dragging');
  drag.group.position.set(drag.originalX, 0, drag.originalZ);
  updateHighlight();
  status('Move canceled.');
});

setup.addEventListener('submit', event => {
  event.preventDefault();
  const hasFurniture = state.items.length > 0;
  request(hasFurniture ? '/api/room' : '/api/generate', hasFurniture ? 'PUT' : 'POST',
    { revision: state.revision, room: questionnaire() },
    hasFurniture ? 'Settings and layout saved.' : 'Generated and saved.',
    hasFurniture ? 'Applying settings…' : 'Generating layout…', true);
});
setup.addEventListener('input', () => {
  updateSettingsStatus();
});
setup.addEventListener('change', updateSettingsStatus);

el('perspective').addEventListener('click', () => {
  fitCamera(false);
});
el('top-view').addEventListener('click', () => {
  fitCamera(true);
});
el('reset-camera').addEventListener('click', () => fitCamera(false));

const freshRoomDialog = el('fresh-room-dialog');
el('new-room').addEventListener('click', () => {
  freshRoomDialog.returnValue = '';
  freshRoomDialog.showModal();
});
freshRoomDialog.addEventListener('close', async () => {
  if (freshRoomDialog.returnValue !== 'start') return;
  const success = await request('/api/room/new', 'POST', { revision: state.revision },
    'New design ready.', 'Starting a new design…', true);
  if (success) el('instruction').value = '';
});

revisionForm.addEventListener('submit', async event => {
  event.preventDefault();
  const input = el('instruction');
  const success = await request('/api/revise', 'POST', {
    revision: state.revision,
    instruction: input.value,
  }, 'Revision saved.', 'Revising layout…');
  if (success) input.value = '';
});
document.querySelectorAll('[data-prompt]').forEach(button => {
  button.addEventListener('click', () => {
    el('instruction').value = button.dataset.prompt;
    el('instruction').focus();
  });
});

document.addEventListener('keydown', event => {
  const target = event.target;
  if (target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement
      || target instanceof HTMLSelectElement || target?.isContentEditable) return;
  if (event.ctrlKey && event.key.toLowerCase() === 'z') {
    event.preventDefault();
    el(event.shiftKey ? 'redo' : 'undo').click();
    return;
  }
  if (event.ctrlKey && event.key.toLowerCase() === 'y') {
    event.preventDefault();
    el('redo').click();
    return;
  }
  if (busy || !selectedItem()) return;
  if (event.key === 'Delete' || event.key === 'Backspace') {
    event.preventDefault();
    el('delete').click();
  } else if (event.key.toLowerCase() === 'r') {
    event.preventDefault();
    el('rotate').click();
  }
});

document.addEventListener('keydown', event => {
  const input = event.target;
  if (!(input instanceof HTMLInputElement) || input.type !== 'number') return;
  if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
  event.preventDefault();
  const step = Number(input.dataset.step || input.step);
  if (!Number.isFinite(step) || step <= 0) return;
  const direction = event.key === 'ArrowUp' ? 1 : -1;
  const decimals = (String(step).split('.')[1] || '').length;
  const current = input.value === '' ? 0 : Number(input.value);
  if (!Number.isFinite(current)) return;
  let next = Math.round((current + step * direction) * (10 ** decimals)) / (10 ** decimals);
  if (input.min !== '' && next < Number(input.min)) next = Number(input.min);
  if (input.max !== '' && next > Number(input.max)) next = Number(input.max);
  input.value = String(next);
  input.dispatchEvent(new Event('input', { bubbles: true }));
  input.dispatchEvent(new Event('change', { bubbles: true }));
});

request('/api/room', 'GET', null, 'Room loaded.', 'Loading room…', true);

// Test hook: screen coordinates of a furniture piece's center (used by browser automation).
window.__screenOf = id => {
  const group = furniture.get(id);
  if (!group) return null;
  const rect = canvas.getBoundingClientRect();
  const v = new THREE.Vector3(group.position.x, .3, group.position.z).project(camera);
  return { x: rect.left + (v.x + 1) / 2 * rect.width, y: rect.top + (1 - v.y) / 2 * rect.height };
};
