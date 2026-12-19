"""In-page hooks that expose hCaptcha challenge setup data and render telemetry."""

CHALLENGE_HOOK_JS = r"""
(() => {
  window.__hc_log = [];
  window.__hc_msgs = [];
  window.__hc_setups = [];
  window.__hc_createtasks = [];
  window.__hc_images = [];
  window.__hc_draws = [];
  window.__hc_instances = [];

  function note(kind, payload) {
    try {
      const s = JSON.stringify(payload);
      window.__hc_log.push({kind, s: (s || '').slice(0, 3000)});
      if (window.__hc_log.length > 500) window.__hc_log.shift();
    } catch (e) {}
  }

  window.addEventListener('message', (e) => {
    try {
      let d = e.data;
      if (d && typeof d === 'object') d = JSON.stringify(d);
      window.__hc_msgs.push(String(d).slice(0, 8000));
      if (window.__hc_msgs.length > 100) window.__hc_msgs.shift();
    } catch (err) {}
  }, true);

  try {
    const desc = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
    Object.defineProperty(HTMLImageElement.prototype, 'src', {
      configurable: true,
      get: desc.get,
      set(v) {
        try {
          if (window.__hc_images.length < 300) {
            window.__hc_images.push(String(v).slice(0, 300));
          }
        } catch (e) {}
        return desc.set.call(this, v);
      },
    });
  } catch (e) {}

  for (const proto of [window.CanvasRenderingContext2D, window.OffscreenCanvasRenderingContext2D]) {
    if (!proto) continue;
    try {
      const orig = proto.prototype.drawImage;
      proto.prototype.drawImage = function (img) {
        try {
          const args = Array.prototype.slice.call(arguments, 1).map((a) => (typeof a === 'number' ? Math.round(a) : a));
          const src = img && img.src ? String(img.src) : (img && img.tagName ? img.tagName : typeof img);
          const last = window.__hc_draws[window.__hc_draws.length - 1];
          const entry = { w: img && img.width, h: img && img.height, src: src.slice(0, 300), args };
          // collapse consecutive identical draws
          if (!last || last.src !== entry.src || JSON.stringify(last.args) !== JSON.stringify(entry.args) || last.w !== entry.w) {
            window.__hc_draws.push(entry);
            if (window.__hc_draws.length > 800) window.__hc_draws.shift();
          }
        } catch (e) {}
        return orig.apply(this, arguments);
      };
    } catch (e) {}
  }

  let real;
  try {
    Object.defineProperty(window, 'image_label_area_select', {
      configurable: true,
      get() { return real; },
      set(v) {
        try {
          note('define', { type: typeof v });
          real = new Proxy(v, {
            construct(target, args, newTarget) {
              const inst = Reflect.construct(target, args, newTarget);
              try {
                window.__hc_instances.push(inst);
                const origSetup = inst.setup;
                inst.setup = function (data, orientation) {
                  try {
                    window.__hc_setups.push({
                      data: JSON.stringify(data).slice(0, 500000),
                      orientation,
                    });
                  } catch (e) {}
                  return origSetup.apply(this, arguments);
                };
                if (inst.view && inst.view.createTask) {
                  const origCreate = inst.view.createTask;
                  inst.view.createTask = function () {
                    try {
                      window.__hc_createtasks.push(JSON.stringify(Array.prototype.slice.call(arguments, 0, 1)).slice(0, 300000));
                    } catch (e) {}
                    return origCreate.apply(this, arguments);
                  };
                }
              } catch (e) {}
              return inst;
            },
            apply(target, thisArg, args) {
              const r = Reflect.apply(target, thisArg, args);
              try { window.__hc_instances.push(r); } catch (e) {}
              return r;
            },
          });
        } catch (e) { real = v; }
      },
    });
  } catch (e) {}
})();
"""

DUMP_JS = r"""
() => {
  const safe = (v, n) => { try { const s = JSON.stringify(v); return s ? s.slice(0, n) : s; } catch (e) { return 'ERR ' + e; } };
  const instances = (window.__hc_instances || []).filter(Boolean).map((i) => {
    const out = {};
    try {
      for (const k of Object.getOwnPropertyNames(i)) {
        const v = i[k];
        if (typeof v === 'function') continue;
        if (k === 'view' || k === 'canvas') continue;
        out[k] = safe(v, 500000);
      }
      out['__served'] = i.served;
      out['__total'] = i._total;
    } catch (e) {}
    return out;
  });
  return {
    log: window.__hc_log || [],
    msgs: window.__hc_msgs || [],
    setups: window.__hc_setups || [],
    createtasks: window.__hc_createtasks || [],
    images: window.__hc_images || [],
    draws: window.__hc_draws || [],
    instances,
  };
}
"""

# Minimal telemetry for the drag solver: record canvas drawImage calls only.
# The full CHALLENGE_HOOK_JS also proxies the hCaptcha classes and image src
# setter; that is useful for recon but unnecessary for solving and is easier
# for a risk engine to notice.
DRAG_HOOK_JS = r"""
(() => {
  window.__hc_draws = [];
  for (const proto of [window.CanvasRenderingContext2D, window.OffscreenCanvasRenderingContext2D]) {
    if (!proto) continue;
    try {
      const orig = proto.prototype.drawImage;
      proto.prototype.drawImage = function (img) {
        try {
          const args = Array.prototype.slice.call(arguments, 1).map((a) => (typeof a === 'number' ? Math.round(a) : a));
          const src = img && img.src ? String(img.src) : (img && img.tagName ? img.tagName : typeof img);
          const last = window.__hc_draws[window.__hc_draws.length - 1];
          const entry = { w: img && img.width, h: img && img.height, src: src.slice(0, 300), args };
          if (!last || last.src !== entry.src || JSON.stringify(last.args) !== JSON.stringify(entry.args) || last.w !== entry.w) {
            window.__hc_draws.push(entry);
            if (window.__hc_draws.length > 800) window.__hc_draws.shift();
          }
        } catch (e) {}
        return orig.apply(this, arguments);
      };
    } catch (e) {}
  }
})();
"""

CANVAS_PNG_JS = r"""
() => {
  const c = document.querySelector('canvas');
  return c ? c.toDataURL('image/png') : null;
}
"""

CANVAS_BOX_JS = r"""
() => {
  const c = document.querySelector('canvas');
  if (!c) return null;
  const r = c.getBoundingClientRect();
  return { x: r.x, y: r.y, w: r.width, h: r.height, iw: c.width, ih: c.height };
}
"""
