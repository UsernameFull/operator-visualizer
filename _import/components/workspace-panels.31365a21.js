/** Reorderable native disclosure panels. Moving a panel preserves its live DOM. */
const STATE_VERSION = 1;
const MAX_SAVED_PANELS = 128;
const validId = value => typeof value === 'string' && value.length > 0 && value.length <= 160;

function readState(storageKey, view) {
  const empty = {order: [], open: Object.create(null)};
  if (!storageKey) return empty;
  try {
    const state = JSON.parse(view.localStorage.getItem(storageKey));
    if (!state || typeof state !== 'object' || Array.isArray(state) || state.version !== STATE_VERSION) return empty;
    const order = Array.isArray(state.order)
      ? [...new Set(state.order.filter(validId))].slice(0, MAX_SAVED_PANELS) : [];
    const open = Object.create(null);
    if (state.open && typeof state.open === 'object' && !Array.isArray(state.open)) {
      for (const [id, value] of Object.entries(state.open).slice(0, MAX_SAVED_PANELS)) {
        if (validId(id) && typeof value === 'boolean') open[id] = value;
      }
    }
    return {order, open};
  } catch {
    return empty;
  }
}

export function createPanelStack({storageKey, invalidation} = {}) {
  const doc = document;
  const view = doc.defaultView ?? globalThis;
  const usePointerEvents = typeof view.PointerEvent === 'function';
  const key = typeof storageKey === 'string' && storageKey.trim() ? storageKey : null;
  const saved = readState(key, view);
  let preferredOrder = saved.order;
  let destroyed = false;
  let dragging = null;
  let pointerDrag = null;
  let dropTarget = null;
  let suppressedPanel = null;
  let suppressUntil = 0;
  const records = new Map();
  const byPanel = new Map();
  const listeners = [];
  const root = doc.createElement('div');
  root.className = 'workspace-panels';
  const announcement = doc.createElement('div');
  announcement.className = 'wp-announcement';
  announcement.setAttribute('aria-live', 'polite');
  announcement.setAttribute('aria-atomic', 'true');
  root.append(announcement);

  function listen(node, type, handler, options) {
    node.addEventListener(type, handler, options);
    listeners.push(() => node.removeEventListener(type, handler, options));
  }

  const ordered = () => Array.from(root.children).map(panel => byPanel.get(panel)).filter(Boolean);

  function save() {
    if (destroyed) return;
    const panels = ordered();
    preferredOrder = panels.map(record => record.id);
    if (!key) return;
    try {
      view.localStorage.setItem(key, JSON.stringify({
        version: STATE_VERSION,
        order: preferredOrder,
        open: Object.fromEntries(panels.map(record => [record.id, record.panel.open]))
      }));
    } catch {
      // Storage may be disabled or full; the live workspace still works.
    }
  }

  function updateButtons() {
    const panels = ordered();
    panels.forEach((record, index) => {
      record.up.disabled = index === 0;
      record.down.disabled = index === panels.length - 1;
    });
  }

  function announceMove(record) {
    const panels = ordered();
    announcement.textContent = `“${record.title}”已移至第 ${panels.indexOf(record) + 1} 项，共 ${panels.length} 项。`;
  }

  function clearDropTarget() {
    if (dropTarget) dropTarget.record.panel.classList.remove('wp-drop-before', 'wp-drop-after');
    dropTarget = null;
  }

  function endDrag() {
    const pointer = pointerDrag;
    pointerDrag = null;
    if (pointer) {
      try {
        if (pointer.record.summary.hasPointerCapture?.(pointer.id)) pointer.record.summary.releasePointerCapture(pointer.id);
      } catch {
        // Capture may already have ended when a pointer is cancelled or detached.
      }
    }
    if (dragging) {
      dragging.panel.classList.remove('wp-dragging');
      suppressedPanel = dragging.panel;
      suppressUntil = Date.now() + 350;
    }
    dragging = null;
    clearDropTarget();
  }

  function beginDrag(record) {
    dragging = record;
    suppressedPanel = record.panel;
    suppressUntil = Infinity;
    record.panel.classList.add('wp-dragging');
  }

  function panelFrom(target) {
    return byPanel.get(target?.closest?.('.wp-panel'));
  }

  function markTarget(record, clientY) {
    if (!record || record === dragging) {
      clearDropTarget();
      return;
    }
    const box = record.summary.getBoundingClientRect();
    const after = clientY >= box.top + box.height / 2;
    if (dropTarget?.record === record && dropTarget.after === after) return;
    clearDropTarget();
    dropTarget = {record, after};
    record.panel.classList.add(after ? 'wp-drop-after' : 'wp-drop-before');
  }

  function markPointerTarget(event) {
    markTarget(panelFrom(doc.elementFromPoint(event.clientX, event.clientY)), event.clientY);
  }

  function commitMove() {
    if (!dragging || !dropTarget) return;
    const target = dropTarget.record.panel;
    root.insertBefore(dragging.panel, dropTarget.after ? target.nextSibling : target);
    updateButtons();
    save();
    announceMove(dragging);
  }

  function changed(record) {
    if (destroyed || record.lastOpen === record.panel.open) return;
    record.lastOpen = record.panel.open;
    save();
    record.onToggle?.(record.panel.open);
  }

  listen(root, 'toggle', event => {
    const record = byPanel.get(event.target);
    if (record) changed(record);
  }, true);

  listen(root, 'pointerdown', event => {
    if (!usePointerEvents || event.button !== 0 || event.isPrimary === false || pointerDrag) return;
    const record = panelFrom(event.target);
    if (!record || !record.summary.contains(event.target) || event.target?.closest?.('button,a,input,select,textarea')) return;
    pointerDrag = {record, id: event.pointerId, x: event.clientX, y: event.clientY, active: false};
  }, true);

  listen(doc, 'pointermove', event => {
    if (!pointerDrag || event.pointerId !== pointerDrag.id) return;
    if (!pointerDrag.active) {
      if (Math.hypot(event.clientX - pointerDrag.x, event.clientY - pointerDrag.y) < 6) return;
      pointerDrag.active = true;
      beginDrag(pointerDrag.record);
      try {
        pointerDrag.record.summary.setPointerCapture(event.pointerId);
      } catch {
        // Document listeners also cover environments without working capture.
      }
    }
    event.preventDefault();
    // Pointer capture keeps event.target on the source; hit-test the actual position.
    markPointerTarget(event);
  }, {passive: false});

  listen(doc, 'pointerup', event => {
    if (!pointerDrag || event.pointerId !== pointerDrag.id) return;
    if (pointerDrag.active) {
      event.preventDefault();
      markPointerTarget(event);
      commitMove();
    }
    endDrag();
  });

  listen(doc, 'pointercancel', event => {
    if (pointerDrag && event.pointerId === pointerDrag.id) endDrag();
  });

  listen(doc, 'lostpointercapture', event => {
    if (pointerDrag && event.pointerId === pointerDrag.id && event.target === pointerDrag.record.summary) endDrag();
  });

  listen(doc, 'keydown', event => {
    if (event.key === 'Escape' && (pointerDrag || dragging)) {
      event.preventDefault();
      endDrag();
    }
  });

  listen(root, 'click', event => {
    const button = event.target?.closest?.('.wp-move');
    const record = panelFrom(event.target);
    if (button && record && record.summary.contains(button)) {
      event.preventDefault();
      event.stopPropagation();
      if (button.disabled) return;
      const panels = ordered();
      const index = panels.indexOf(record);
      const delta = button === record.up ? -1 : 1;
      const target = panels[index + delta];
      if (!target) return;
      root.insertBefore(record.panel, delta < 0 ? target.panel : target.panel.nextSibling);
      updateButtons();
      save();
      announceMove(record);
      // A move can disable its originating boundary button; keep keyboard focus usable.
      (button.disabled ? record.summary : button).focus({preventScroll: true});
      return;
    }
    if (record && record.summary.contains(event.target) && record.panel === suppressedPanel && Date.now() <= suppressUntil) {
      event.preventDefault();
      event.stopPropagation();
      suppressedPanel = null;
    }
  }, true);

  listen(root, 'dragstart', event => {
    const record = panelFrom(event.target);
    if (usePointerEvents || !record || !record.summary.contains(event.target) || event.target?.closest?.('.wp-move') || !event.dataTransfer) {
      event.preventDefault();
      return;
    }
    beginDrag(record);
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData('text/plain', record.id);
  });

  listen(root, 'dragover', event => {
    if (usePointerEvents || !dragging) return;
    const record = panelFrom(event.target);
    if (!record || record === dragging) {
      clearDropTarget();
      return;
    }
    event.preventDefault();
    if (event.dataTransfer) event.dataTransfer.dropEffect = 'move';
    markTarget(record, event.clientY);
  });

  listen(root, 'dragleave', event => {
    if (!usePointerEvents && !root.contains(event.relatedTarget)) clearDropTarget();
  });

  listen(root, 'drop', event => {
    if (usePointerEvents || !dragging) return;
    event.preventDefault();
    if (dropTarget && panelFrom(event.target) === dropTarget.record) {
      commitMove();
    }
    endDrag();
  });

  listen(root, 'dragend', () => { if (!usePointerEvents) endDrag(); });

  function add({id, title, note, content, open = false, onToggle} = {}) {
    if (destroyed) throw new Error('Cannot add a panel to a destroyed workspace.');
    if (!validId(id) || records.has(id)) throw new Error('Panel id must be a unique nonempty string of at most 160 characters.');
    if (typeof title !== 'string' || !title.trim()) throw new Error('Panel title must be a nonempty string.');
    if (onToggle !== undefined && typeof onToggle !== 'function') throw new Error('Panel onToggle must be a function.');
    const panel = doc.createElement('details');
    panel.className = 'wp-panel';
    panel.dataset.panelId = id;
    panel.open = Object.hasOwn(saved.open, id) ? saved.open[id] : Boolean(open);
    const summary = doc.createElement('summary');
    summary.className = 'wp-summary';
    summary.draggable = !usePointerEvents;
    const grip = doc.createElement('span');
    grip.className = 'wp-grip';
    grip.textContent = '⠿';
    grip.title = '拖动标题调整顺序';
    grip.setAttribute('aria-hidden', 'true');
    const arrow = doc.createElement('span');
    arrow.className = 'wp-arrow';
    arrow.textContent = '›';
    arrow.setAttribute('aria-hidden', 'true');
    const label = doc.createElement('span');
    label.className = 'wp-title';
    label.textContent = title;
    summary.append(grip, arrow, label);
    if (note != null && String(note)) {
      const description = doc.createElement('span');
      description.className = 'wp-note';
      description.textContent = String(note);
      description.title = String(note);
      summary.append(description);
    }
    const controls = doc.createElement('span');
    controls.className = 'wp-moves';
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', `调整“${title}”顺序`);
    const buttons = ['上移', '下移'].map((action, index) => {
      const button = doc.createElement('button');
      button.type = 'button';
      button.className = 'wp-move';
      button.draggable = false;
      button.textContent = index ? '↓' : '↑';
      button.setAttribute('aria-label', `${action}“${title}”`);
      button.title = action;
      controls.append(button);
      return button;
    });
    summary.append(controls);
    const body = doc.createElement('div');
    body.className = 'wp-body';
    if (content != null) body.append(content);
    panel.append(summary, body);
    const record = {id, title, panel, body, summary, up: buttons[0], down: buttons[1], onToggle, lastOpen: panel.open, sequence: records.size};
    records.set(id, record);
    byPanel.set(panel, record);
    // Restore incrementally without writing: callers add their panels one at a time.
    const ranks = new Map(preferredOrder.map((value, index) => [value, index]));
    const sorted = [...records.values()].sort((a, b) =>
      (ranks.get(a.id) ?? Infinity) - (ranks.get(b.id) ?? Infinity) || a.sequence - b.sequence);
    for (const item of sorted) root.append(item.panel);
    updateButtons();
    return {panel, body, summary};
  }

  function open(id) {
    const record = records.get(id);
    if (destroyed || !record) return false;
    record.panel.open = true;
    changed(record);
    return true;
  }

  function destroy() {
    if (destroyed) return;
    endDrag();
    destroyed = true;
    for (const remove of listeners.splice(0)) remove();
    for (const record of records.values()) record.summary.draggable = false;
  }

  invalidation?.then(destroy, destroy);
  return {root, add, open, destroy};
}
