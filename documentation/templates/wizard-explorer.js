// Interactive wizard explorer & catalog filter for Matformer documentation.
// Zero dependencies: evaluates the exact JSON bundle exported by matformer.wizards.engine.export_bundle(),
// updating step visibility, validation, YAML config, MDAT commands, and RPC action payloads live.
(function (root) {
  "use strict";

  var UNSET = Symbol("UNSET");
  var REF_FULL = /^\$\{([^}]+)\}$/;
  var REF_ANY = /\$\{([^}]+)\}/g;
  var INT_RE = /^-?\d+$/;
  var FLOAT_RE = /^-?\d+\.\d+$/;
  var KEY_RE = /^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)(\s+)(.*)$/;
  var BARE_RE = /^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)\s*$/;

  function isPlainObject(v) {
    return v !== null && typeof v === "object" && !Array.isArray(v);
  }

  function deepClone(v) {
    return v === undefined ? undefined : JSON.parse(JSON.stringify(v));
  }

  function isEmptyStr(v) {
    return typeof v === "string" && !v.trim();
  }

  function isTruthy(v) {
    if (Array.isArray(v)) return v.length > 0;
    if (isPlainObject(v)) return Object.keys(v).length > 0;
    return Boolean(v);
  }

  // ── Pure expression, filter & condition engine (mirrors matformer/wizards/expr.py) ────────
  function parseStringList(val) {
    if (val === null || val === undefined) return [];
    if (typeof val === "string") {
      var raw = val.trim();
      if (!raw) return [];
      if ((raw[0] === "[" && raw[raw.length - 1] === "]") || (raw[0] === "(" && raw[raw.length - 1] === ")")) {
        try {
          var parsed = JSON.parse(raw.replace(/'/g, '"'));
          if (Array.isArray(parsed)) return parseStringList(parsed);
        } catch (e) {}
        raw = raw.slice(1, -1);
      }
      return raw.split(/[,\n]+/).map(function (p) {
        return p.trim().replace(/^['"]|['"]$/g, "");
      }).filter(Boolean);
    }
    if (Array.isArray(val)) {
      var out = [];
      val.forEach(function (item) {
        if (item === null || item === undefined) return;
        if (Array.isArray(item)) out = out.concat(parseStringList(item));
        else {
          var t = String(item).trim();
          if (t && (t[0] === "[" || t[0] === "(") && (t[t.length - 1] === "]" || t[t.length - 1] === ")")) {
            out = out.concat(parseStringList(t));
          } else if (t) {
            out.push(t);
          }
        }
      });
      return out;
    }
    var s = String(val).trim();
    return s ? [s] : [];
  }

  function coerce(kind, val) {
    if (val === null || val === undefined || typeof val !== "string") return val;
    var raw = val.trim();
    if (!raw) return (kind === "int" || kind === "float" || kind === "json" || kind === "bool") ? null : "";
    if (kind === "int") {
      var n = Number(raw);
      return Number.isFinite(n) ? Math.trunc(n) : val;
    }
    if (kind === "float") {
      var f = Number(raw);
      return Number.isFinite(f) ? f : val;
    }
    if (kind === "bool") {
      var low = raw.toLowerCase();
      if (low === "true" || low === "1" || low === "yes" || low === "y") return true;
      if (low === "false" || low === "0" || low === "no" || low === "n") return false;
      return null;
    }
    if (kind === "json") {
      try { return JSON.parse(raw); } catch (e) { return val; }
    }
    if (kind === "choice" && (raw.toLowerCase() === "true" || raw.toLowerCase() === "false")) {
      return raw.toLowerCase() === "true";
    }
    return val;
  }

  function getPath(obj, path) {
    if (!isPlainObject(obj)) return UNSET;
    if (Object.prototype.hasOwnProperty.call(obj, path)) return obj[path];
    var parts = String(path).split(".");
    var node = obj;
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i];
      if (isPlainObject(node) && Object.prototype.hasOwnProperty.call(node, p)) {
        node = node[p];
      } else if (Array.isArray(node) && INT_RE.test(p)) {
        var idx = parseInt(p, 10);
        if (idx < 0) idx = node.length + idx;
        if (idx >= 0 && idx < node.length) node = node[idx];
        else return UNSET;
      } else {
        return UNSET;
      }
    }
    return node;
  }

  function setPath(rootObj, path, value) {
    var parts = String(path).split(".");
    var node = rootObj;
    for (var i = 0; i < parts.length - 1; i++) {
      var p = parts[i];
      if (Array.isArray(node) && INT_RE.test(p)) {
        var idx = parseInt(p, 10);
        if (idx < 0) idx = node.length + idx;
        node = node[idx];
      } else if (isPlainObject(node[p]) || Array.isArray(node[p])) {
        node = node[p];
      } else {
        node[p] = /^\d+$/.test(parts[i + 1]) ? [] : {};
        node = node[p];
      }
    }
    var last = parts[parts.length - 1];
    if (Array.isArray(node) && INT_RE.test(last)) {
      var lidx = parseInt(last, 10);
      if (lidx < 0) lidx = node.length + lidx;
      node[lidx] = value;
    } else if (isPlainObject(node)) {
      node[last] = value;
    }
  }

  function delPath(rootObj, path) {
    var parts = String(path).split(".");
    var node = rootObj;
    for (var i = 0; i < parts.length - 1; i++) {
      var p = parts[i];
      if (isPlainObject(node) && Object.prototype.hasOwnProperty.call(node, p)) node = node[p];
      else if (Array.isArray(node) && INT_RE.test(p)) {
        var idx = parseInt(p, 10);
        if (idx < 0) idx = node.length + idx;
        if (idx >= 0 && idx < node.length) node = node[idx];
        else return;
      } else return;
    }
    if (isPlainObject(node)) delete node[parts[parts.length - 1]];
  }

  function cleanDict(obj, omitEmpty) {
    if (omitEmpty === undefined) omitEmpty = true;
    if (isPlainObject(obj)) {
      var out = {};
      Object.keys(obj).forEach(function (k) {
        var cleaned = cleanDict(obj[k], omitEmpty);
        if (omitEmpty && (cleaned === null || cleaned === undefined || isEmptyStr(cleaned))) return;
        out[k] = cleaned;
      });
      return out;
    }
    if (Array.isArray(obj)) {
      return obj.map(function (v) { return cleanDict(v, omitEmpty); });
    }
    return obj;
  }

  function parseLiteral(arg) {
    var s = String(arg).trim();
    if (s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === "'" || s[0] === '"')) return s.slice(1, -1);
    if (s === "true") return true;
    if (s === "false") return false;
    if (s === "null") return null;
    if (INT_RE.test(s)) return parseInt(s, 10);
    if (FLOAT_RE.test(s)) return parseFloat(s);
    return s;
  }

  function resolveAtom(atom, ctx) {
    var s = String(atom || "").trim();
    if ((s.length >= 2 && s[0] === s[s.length - 1] && (s[0] === "'" || s[0] === '"')) ||
        s === "true" || s === "false" || s === "null" || INT_RE.test(s) || FLOAT_RE.test(s)) {
      return parseLiteral(s);
    }
    var key = s.indexOf("answers.") === 0 ? s.slice(8) : s;
    if (isPlainObject(ctx.__doc__)) {
      var fromDoc = getPath(ctx.__doc__, key);
      if (fromDoc !== UNSET) return fromDoc;
    }
    return getPath(ctx, key);
  }

  function toBool(v) {
    if (typeof v === "boolean") return v;
    if (v === null || v === undefined || v === "") return false;
    return Boolean(typeof v === "string" ? coerce("bool", v) : v);
  }

  function toPositive(v) {
    var n = typeof v === "string" ? coerce("int", v) : v;
    return (typeof n === "number" && Number.isFinite(n) && n > 0) ? n : null;
  }

  var FILTERS = {
    "default": function (v, a) { return (v === null || v === undefined || v === "" || (Array.isArray(v) && !v.length)) ? parseLiteral(a) : v; },
    "nonempty": function (v) {
      if (v === null || v === undefined || v === "") return null;
      if (Array.isArray(v) && !v.length) return null;
      if (isPlainObject(v) && !Object.keys(v).length) return null;
      return v;
    },
    "list": function (v) { return parseStringList(v); },
    "int": function (v) { var n = coerce("int", v); return (typeof n === "number" && Number.isInteger(n)) ? n : null; },
    "float": function (v) { var n = coerce("float", v); return (typeof n === "number" && Number.isFinite(n)) ? n : null; },
    "bool": function (v) { return toBool(v); },
    "flag": function (v) { return toBool(v) ? true : null; },
    "positive": function (v) { return toPositive(v); },
    "json": function (v) { return coerce("json", v); },
    "int_list": function (v) {
      if (v === null || v === undefined || v === "") return null;
      if (Array.isArray(v)) return v;
      var p = coerce("json", v);
      if (Array.isArray(p)) return p;
      return parseStringList(v).map(function (x) { return parseInt(x, 10); }).filter(Number.isFinite);
    },
    "len": function (v) { return v == null ? 0 : (v.length != null ? v.length : Object.keys(v).length); },
    "join": function (v, a) { return (Array.isArray(v) ? v : []).map(String).join(a ? String(parseLiteral(a)) : ", "); },
    "trim": function (v) { return v == null ? "" : String(v).trim(); },
    "lower": function (v) { return v == null ? "" : String(v).toLowerCase(); },
    "ext": function (v) {
      var t = String(v || "").trim();
      var dot = t.lastIndexOf(".");
      return dot >= 0 ? t.slice(dot + 1).toLowerCase() : "";
    },
    "add": function (v, a) { return (v === null || v === undefined || v === "") ? null : Math.trunc(Number(v)) + Math.trunc(Number(parseLiteral(a))); },
    "min": function (v, a) { return (v === null || v === undefined || v === "") ? null : Math.min(Math.trunc(Number(v)), Math.trunc(Number(parseLiteral(a)))); },
    "map": function (v, a) {
      var tbl = {};
      a.split(",").forEach(function (pair) {
        var idx = pair.indexOf("=");
        if (idx >= 0) tbl[pair.slice(0, idx).trim()] = parseLiteral(pair.slice(idx + 1).trim());
      });
      var key = String(v);
      return Object.prototype.hasOwnProperty.call(tbl, key) ? tbl[key] : v;
    }
  };

  function evalExpr(expr, ctx) {
    var parts = String(expr).split("|").map(function (p) { return p.trim(); });
    var alts = parts[0].split("??");
    var val = UNSET;
    for (var i = 0; i < alts.length; i++) {
      var cand = resolveAtom(alts[i], ctx);
      if (cand !== UNSET && cand !== null && cand !== undefined && cand !== "") { val = cand; break; }
      if (val === UNSET && cand !== UNSET) val = cand;
    }
    if (val === UNSET) {
      if (parts.length === 1) return UNSET;
      val = null;
    }
    for (var j = 1; j < parts.length; j++) {
      var spec = parts[j];
      var paren = spec.indexOf("(");
      var name = (paren >= 0 ? spec.slice(0, paren) : spec).trim();
      var arg = paren >= 0 ? spec.slice(paren + 1, spec.endsWith(")") ? -1 : undefined) : "";
      if (FILTERS[name]) val = FILTERS[name](val, arg);
    }
    return val;
  }

  function substitute(value, ctx) {
    if (typeof value === "string") {
      var m = value.trim().match(REF_FULL);
      if (m) {
        var got = evalExpr(m[1], ctx);
        return got === UNSET ? value : got;
      }
      return value.replace(REF_ANY, function (whole, inner) {
        var g = evalExpr(inner, ctx);
        if (g === UNSET) return whole;
        if (g === null || g === undefined) return "";
        if (typeof g === "boolean") return g ? "True" : "False";
        return String(g);
      });
    }
    if (Array.isArray(value)) return value.map(function (x) { return substitute(x, ctx); });
    if (isPlainObject(value)) {
      var out = {};
      Object.keys(value).forEach(function (k) { out[k] = substitute(value[k], ctx); });
      return out;
    }
    return value;
  }

  function resolved(value, ctx) {
    var r = substitute(value, ctx);
    return (typeof r === "string" && r.indexOf("${") >= 0) ? null : r;
  }

  function numCmp(v, target, fn) {
    var n = typeof v === "string" ? coerce("float", v) : v;
    return typeof n === "number" && Number.isFinite(n) && fn(n, target);
  }

  function testCondition(cond, ctx) {
    if (!cond) return true;
    if (Array.isArray(cond)) return cond.every(function (c) { return testCondition(c, ctx); });
    if (cond.any) return cond.any.some(function (c) { return testCondition(c, ctx); });
    if (cond.all) return cond.all.every(function (c) { return testCondition(c, ctx); });
    if (cond.not) return !testCondition(cond.not, ctx);
    var raw = resolveAtom(cond.field || "", ctx);
    var v = raw === UNSET ? null : raw;
    if (Object.prototype.hasOwnProperty.call(cond, "is")) return v === cond.is;
    if (Object.prototype.hasOwnProperty.call(cond, "in")) return Array.isArray(cond["in"]) && cond["in"].indexOf(v) >= 0;
    if (Object.prototype.hasOwnProperty.call(cond, "not_in")) return !Array.isArray(cond.not_in) || cond.not_in.indexOf(v) < 0;
    if (cond.truthy) return isTruthy(v);
    if (Object.prototype.hasOwnProperty.call(cond, "contains")) {
      return Array.isArray(v) ? v.indexOf(cond.contains) >= 0 : String(v || "").indexOf(String(cond.contains)) >= 0;
    }
    if (Object.prototype.hasOwnProperty.call(cond, "not_contains")) {
      return Array.isArray(v) ? v.indexOf(cond.not_contains) < 0 : String(v || "").indexOf(String(cond.not_contains)) < 0;
    }
    if (Object.prototype.hasOwnProperty.call(cond, "exists")) return (v !== null && v !== undefined) === Boolean(cond.exists);
    if (Object.prototype.hasOwnProperty.call(cond, "gt")) return numCmp(v, cond.gt, function (a, b) { return a > b; });
    if (Object.prototype.hasOwnProperty.call(cond, "lt")) return numCmp(v, cond.lt, function (a, b) { return a < b; });
    if (Object.prototype.hasOwnProperty.call(cond, "startswith")) return String(v || "").indexOf(String(cond.startswith)) === 0;
    if (Object.prototype.hasOwnProperty.call(cond, "not_startswith")) return String(v || "").indexOf(String(cond.not_startswith)) !== 0;
    if (Object.prototype.hasOwnProperty.call(cond, "endswith")) {
      var list = Array.isArray(cond.endswith) ? cond.endswith : [String(cond.endswith)];
      var low = String(v || "").toLowerCase();
      return list.some(function (s) { return low.endsWith(String(s).toLowerCase()); });
    }
    return true;
  }

  // ── Pure wizard engine (mirrors matformer/wizards/engine.py) ──────────────────────────────
  function isRequired(field, values) {
    return Boolean(field.required) || (Boolean(field.required_when) && testCondition(field.required_when, values));
  }

  function baseValues(bundle, answers) {
    var vals = {};
    (bundle.steps || []).forEach(function (step) {
      (step.fields || []).forEach(function (f) {
        if (!Object.prototype.hasOwnProperty.call(vals, f.name)) vals[f.name] = f.default !== undefined ? f.default : null;
      });
    });
    if (answers) {
      Object.keys(answers).forEach(function (k) {
        if (answers[k] !== null && answers[k] !== undefined) vals[k] = answers[k];
      });
    }
    return vals;
  }

  function flatten(mapping, prefix) {
    var out = {};
    if (!isPlainObject(mapping)) return out;
    Object.keys(mapping).forEach(function (k) {
      var p = prefix ? prefix + "." + k : k;
      var v = mapping[k];
      if (isPlainObject(v)) Object.assign(out, flatten(v, p));
      else if (Array.isArray(v) && v.length && isPlainObject(v[0])) {
        Object.assign(out, flatten(v[0], p));
        out[p] = v;
      } else out[p] = v;
    });
    return out;
  }

  function stepPreset(step, bundle, values) {
    var name = resolved(step.preset, values);
    return (name && bundle.presets && bundle.presets[name]) ? bundle.presets[name] : null;
  }

  function variantsOf(step, preset, values) {
    var vars = Object.assign({}, (preset && preset.variants) || {});
    var vby = step.variant_by || {};
    Object.keys(vby).forEach(function (sec) {
      var rule = vby[sec];
      var ref = rule.field;
      var val = (typeof ref === "string" && ref.indexOf("${") !== 0) ? values[ref] : resolved(ref, values);
      if (typeof val === "string" && val.trim()) {
        var tbl = rule.map || {};
        if (Object.prototype.hasOwnProperty.call(tbl, val)) vars[sec] = tbl[val];
        else if (Object.prototype.hasOwnProperty.call(tbl, val.trim().toLowerCase())) vars[sec] = tbl[val.trim().toLowerCase()];
        else vars[sec] = val.trim();
      }
    });
    return vars;
  }

  function applyPresetToFields(fields, preset) {
    if (!preset) return fields;
    var pvals = flatten(preset.values || {});
    var focus = preset.focus || [];
    var req = preset.required || [];
    var pos = preset.positive || [];
    var focusedSecs = {};
    focus.forEach(function (p) { if (p.indexOf(".") >= 0) focusedSecs[p.split(".")[0]] = true; });
    return fields.map(function (raw) {
      var f = Object.assign({}, raw);
      if (Object.prototype.hasOwnProperty.call(pvals, f.name)) f.default = pvals[f.name];
      if (f.name.indexOf(".") >= 0) {
        if (focus.indexOf(f.name) >= 0) f.advanced = false;
        else if (focusedSecs[f.name.split(".")[0]] && !(f.when && !f.advanced)) f.advanced = true;
      }
      if (req.indexOf(f.name) >= 0 && !f.required_when) f.required = true;
      if (pos.indexOf(f.name) >= 0) f.positive = true;
      return f;
    });
  }

  function generatedConfigFields(step, bundle, preset, values) {
    if (!preset) return [];
    var meta = bundle.registry_meta || {};
    var schemas = meta.schemas || {};
    var defVars = meta.default_variants || {};
    var vars = variantsOf(step, preset, values);
    var sections = step.sections || preset.sections || [];
    var pvals = flatten(preset.values || {});
    var focus = preset.focus || [];
    var focusRank = {};
    focus.forEach(function (p, i) { focusRank[p] = i; });
    var req = preset.required || [];
    var pos = preset.positive || [];
    var out = [];

    sections.forEach(function (sec) {
      var variant = vars[sec] || defVars[sec];
      var sch = schemas[sec + ":" + variant];
      if (!sch || !sch.fields) return;
      var entries = sch.fields.map(function (raw) {
        var e = Object.assign({}, raw);
        if (Object.prototype.hasOwnProperty.call(pvals, e.name)) e.default = pvals[e.name];
        var isFoc = focus.indexOf(e.name) >= 0 || focus.some(function (p) { return e.name.indexOf(p + ".") === 0; });
        e.advanced = !isFoc;
        e.required = req.indexOf(e.name) >= 0;
        if (pos.indexOf(e.name) >= 0) e.positive = true;
        return e;
      });
      entries.sort(function (a, b) {
        var ar = a.advanced ? 1 : 0, br = b.advanced ? 1 : 0;
        if (ar !== br) return ar - br;
        if (ar === 0) {
          var ai = Object.prototype.hasOwnProperty.call(focusRank, a.name) ? focusRank[a.name] : focus.length;
          var bi = Object.prototype.hasOwnProperty.call(focusRank, b.name) ? focusRank[b.name] : focus.length;
          return ai - bi;
        }
        return 0;
      });
      out = out.concat(entries);
    });
    return out;
  }

  function stepFields(step, bundle, values) {
    var preset = stepPreset(step, bundle, values);
    var staticFields = applyPresetToFields((step.fields || []).map(function (f) { return Object.assign({}, f); }), preset);
    if (step.generator !== "config" || !preset) return staticFields;
    var gen = generatedConfigFields(step, bundle, preset, values);
    var seen = {};
    staticFields.forEach(function (f) { seen[f.name] = true; });
    var before = staticFields.filter(function (f) { return f.position !== "after"; });
    var after = staticFields.filter(function (f) { return f.position === "after"; });
    return before.concat(gen.filter(function (f) { return !seen[f.name]; })).concat(after);
  }

  function visibleSteps(bundle, values) {
    var out = [];
    (bundle.steps || []).forEach(function (step) {
      if (testCondition(step.when, values)) {
        out.push({ step: step, fields: stepFields(step, bundle, values) });
      }
    });
    return out;
  }

  function checkValidations(rules, values) {
    var errs = [];
    (rules || []).forEach(function (r) {
      if (!testCondition(r.when, values)) return;
      if (r.require_any && !r.require_any.some(function (k) { return String(values[k] || "").trim().length > 0; })) {
        errs.push(r.message || ("One of " + r.require_any.join(", ") + " is required"));
      }
    });
    return errs;
  }

  function validateStepFields(step, fields, answers, values) {
    var errs = [];
    fields.forEach(function (f) {
      if (!testCondition(f.when, values) || !isRequired(f, values)) return;
      var val = Object.prototype.hasOwnProperty.call(answers, f.name) ? answers[f.name] : f.default;
      if (val === null || val === undefined || isEmptyStr(val)) {
        errs.push((f.label || f.name) + " is required");
      }
    });
    return errs.concat(checkValidations(step.validations, values));
  }

  function validate(bundle, answers) {
    var ans = answers || {};
    var values = baseValues(bundle, ans);
    var errs = [];
    visibleSteps(bundle, values).forEach(function (pair) {
      errs = errs.concat(validateStepFields(pair.step, pair.fields, ans, values));
    });
    return errs.concat(checkValidations(bundle.validations, values));
  }

  function pruneToVariant(entry, section, variant, bundle) {
    if (!variant || !isPlainObject(entry)) return entry;
    var sch = ((bundle.registry_meta || {}).schemas || {})[section + ":" + variant];
    if (!sch || !sch.valid_fields) return entry;
    var allowed = {};
    sch.valid_fields.forEach(function (k) { allowed[k] = true; });
    var out = {};
    Object.keys(entry).forEach(function (k) { if (allowed[k]) out[k] = entry[k]; });
    return out;
  }

  function uniqueName(base, taken) {
    var cand = base || "item", i = 2;
    while (taken[cand]) { cand = base + "_" + i; i += 1; }
    taken[cand] = true;
    return cand;
  }

  function runRule(rule, doc, ctx, bundle) {
    if (!testCondition(rule.when, ctx)) return;
    if (rule.for_each) {
      var items = resolveAtom(rule.for_each, ctx);
      if (!Array.isArray(items)) return;
      var sub = Object.assign({}, rule);
      delete sub.for_each;
      delete sub.when;
      items.forEach(function (item) {
        ctx._item = item;
        runRule(sub, doc, ctx, bundle);
      });
      delete ctx._item;
      return;
    }

    var omit = rule.omit_empty !== false;
    if (rule.set_var) {
      Object.keys(rule.set_var).forEach(function (k) { ctx[k] = substitute(rule.set_var[k], ctx); });
    }

    if (rule.ensure_ref) {
      var sp = rule.ensure_ref;
      var raw = resolveAtom(sp.source_field, ctx);
      var rawRef = (raw === UNSET || raw === null || raw === undefined) ? "" : String(raw).trim();
      var cur = getPath(doc, sp.list_path);
      var entries = Array.isArray(cur) ? cur.slice() : [];
      var names = {};
      entries.forEach(function (e) { if (isPlainObject(e) && e.name) names[e.name] = true; });
      var chosen;
      if (!rawRef || !entries.length) {
        chosen = String(substitute(sp.fallback || "", ctx) || "");
      } else if (names[rawRef]) {
        chosen = rawRef;
      } else {
        chosen = uniqueName((sp.name_prefix || "item") + "_" + entries.length, names);
        var base = deepClone(entries[0]);
        base.name = chosen;
        base[sp.target_field || "data_root"] = rawRef;
        var dot = rawRef.lastIndexOf(".");
        var ext = dot >= 0 ? rawRef.slice(dot + 1).toLowerCase() : "";
        var infer = sp.infer_variant === "file_extensions"
          ? ((bundle.registry_meta || {}).file_extension_variants || {})
          : (sp.infer_variant || {});
        if (ext && infer[ext]) {
          var info = infer[ext];
          var vname = isPlainObject(info) ? info.variant : info;
          if (sp.prune_section) base = pruneToVariant(base, sp.prune_section, vname, bundle);
          base.type = vname;
          if (isPlainObject(info) && info.extra) Object.assign(base, info.extra);
        }
        (sp.drop || []).forEach(function (dk) { delete base[dk]; });
        entries.push(base);
        setPath(doc, sp.list_path, entries);
      }
      ctx[sp.set_var] = chosen;
    }

    if (rule.set) {
      Object.keys(rule.set).forEach(function (p) {
        var v = cleanDict(substitute(rule.set[p], ctx), omit);
        if (v !== null && v !== undefined && !(omit && v === "")) setPath(doc, p, v);
      });
    }

    if (rule.merge) {
      Object.keys(rule.merge).forEach(function (p) {
        var v = cleanDict(substitute(rule.merge[p], ctx), omit);
        if (!isPlainObject(v)) return;
        var ex = getPath(doc, p);
        if (isPlainObject(ex)) Object.assign(ex, v);
        else setPath(doc, p, v);
      });
    }

    if (rule.append) {
      var ap = rule.append;
      var item = cleanDict(substitute(ap.item, ctx), ap.omit_empty !== false);
      if (isPlainObject(item) && ap.prune_section) {
        var pv = ap.prune_variant ? resolved(ap.prune_variant, ctx) : item.type;
        item = pruneToVariant(item, ap.prune_section, pv, bundle);
      }
      var curArr = getPath(doc, ap.path);
      var lst = Array.isArray(curArr) ? curArr.slice() : [];
      if (isPlainObject(item) && ap.unique_name) {
        var taken = {};
        lst.forEach(function (e) { if (isPlainObject(e) && e.name) taken[e.name] = true; });
        item.name = uniqueName(item.name || "item", taken);
      }
      lst.push(item);
      setPath(doc, ap.path, lst);
    }

    if (rule.clone) {
      var cl = rule.clone;
      var src = getPath(doc, cl.from);
      if (isPlainObject(src)) {
        var curL = getPath(doc, cl.to);
        var clList = Array.isArray(curL) ? curL.slice() : [];
        var ov = cleanDict(substitute(cl.overrides || {}, ctx), true);
        var cname = ov.name;
        var exists = cl.skip_if_name_exists && cname && clList.some(function (e) { return isPlainObject(e) && e.name === cname; });
        if (!exists) {
          var entry = Object.assign(deepClone(src), ov);
          var variant = cl.variant ? resolved(cl.variant, ctx) : entry.type;
          if (cl.prune_section && variant) {
            entry = pruneToVariant(entry, cl.prune_section, variant, bundle);
            entry.type = variant;
          }
          (cl.drop || []).forEach(function (dk) { delete entry[dk]; });
          clList.push(entry);
          setPath(doc, cl.to, clList);
        }
      }
    }

    (rule.unset || []).forEach(function (p) { delPath(doc, p); });
    (rule.unset_if_empty || []).forEach(function (p) {
      var v = getPath(doc, p);
      if (v !== UNSET && !isTruthy(v)) delPath(doc, p);
    });
  }

  function configDocument(bundle, answers) {
    var rawAnswers = Object.assign({}, answers || {});
    var values = baseValues(bundle, rawAnswers);
    var meta = bundle.registry_meta || {};
    var multi = {};
    (meta.multi_sections || []).forEach(function (s) { multi[s] = true; });
    var sectionsSet = Object.assign({}, multi);
    (meta.sections || []).forEach(function (s) { sectionsSet[s] = true; });
    var defNames = meta.default_names || {};

    var doc = {};
    var variants = {};
    var inherited = {};

    (bundle.steps || []).forEach(function (step) {
      if (!testCondition(step.when, values)) return;
      var preset = stepPreset(step, bundle, values);
      var stepInherit = {};
      ((preset && preset.inherit_sections) || []).forEach(function (s) { stepInherit[s] = true; inherited[s] = true; });
      var pvals = flatten((preset && preset.values) || {});
      if (preset || step.variant_by) {
        var sv = variantsOf(step, preset, values);
        (step.sections || (preset && preset.sections) || Object.keys(sv)).forEach(function (sec) {
          if (sv[sec]) variants[sec] = sv[sec];
        });
      }
      stepFields(step, bundle, values).forEach(function (f) {
        var fname = f.name;
        if (fname.indexOf(".") < 0) return;
        var sec = fname.split(".")[0];
        if (!sectionsSet[sec] || !testCondition(f.when, values)) return;
        var rawVal;
        if (stepInherit[sec]) {
          if (Object.prototype.hasOwnProperty.call(rawAnswers, fname) && rawAnswers[fname] !== null && rawAnswers[fname] !== "") rawVal = rawAnswers[fname];
          else if (Object.prototype.hasOwnProperty.call(pvals, fname) && pvals[fname] !== null && pvals[fname] !== "") rawVal = pvals[fname];
          else return;
        } else {
          rawVal = Object.prototype.hasOwnProperty.call(rawAnswers, fname) ? rawAnswers[fname] : f.default;
        }
        var val = coerce(f.kind || "text", rawVal);
        if (f.positive && !(typeof val === "number" && Number.isFinite(val) && val > 0)) return;
        if (val === null || val === undefined || isEmptyStr(val)) return;
        if (isPlainObject(val)) {
          var prev = getPath(doc, fname);
          if (isPlainObject(prev)) val = Object.assign({}, prev, val);
        }
        setPath(doc, fname, val);
      });
    });

    Object.keys(variants).forEach(function (sec) {
      if (doc[sec] && variants[sec] && isPlainObject(doc[sec])) {
        doc[sec] = pruneToVariant(doc[sec], sec, variants[sec], bundle);
      }
    });

    Object.keys(doc).forEach(function (sec) {
      if (multi[sec]) {
        var entry = isPlainObject(doc[sec]) ? doc[sec] : {};
        if (!entry.name) entry.name = values[sec + "_name"] || defNames[sec] || sec;
        doc[sec] = [entry];
      }
    });

    Object.keys(variants).forEach(function (sec) {
      if (!doc[sec] || !variants[sec]) return;
      var target = multi[sec] ? doc[sec][0] : doc[sec];
      if (isPlainObject(target)) target.type = variants[sec];
    });

    var ctx = Object.assign({}, values, { __doc__: doc });
    (bundle.config_rules || []).forEach(function (rule) { runRule(rule, doc, ctx, bundle); });

    Object.keys(inherited).forEach(function (sec) {
      if (isPlainObject(doc[sec])) {
        var hasOther = Object.keys(doc[sec]).some(function (k) {
          return k !== "type" && doc[sec][k] !== null && doc[sec][k] !== undefined && doc[sec][k] !== "";
        });
        if (!hasOther) delete doc[sec];
      }
    });
    return doc;
  }

  function resolveAction(bundle, ctx) {
    var raw = bundle.action || {};
    var out = {};
    Object.keys(raw).forEach(function (k) {
      if (k === "commands" || k === "files") {
        var kept = [];
        (raw[k] || []).forEach(function (entry) {
          if (!testCondition(entry.when, ctx)) return;
          var item = substitute(entry, ctx);
          delete item.when;
          if (k === "commands" && isPlainObject(item.args)) {
            var cleanArgs = {};
            Object.keys(item.args).forEach(function (ak) {
              var av = item.args[ak];
              if (av !== null && av !== undefined && !isEmptyStr(av)) cleanArgs[ak] = av;
            });
            item.args = cleanArgs;
          }
          kept.push(item);
        });
        out[k] = kept;
      } else {
        out[k] = substitute(raw[k], ctx);
      }
    });
    return out;
  }

  function yamlScalar(v) {
    if (v === null || v === undefined) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "null";
    var s = String(v);
    if (!s || /^[\s#*&!|>'"%@`,?:-]|[\s]$/.test(s) || /[:#\n\r\t{}[\]]/.test(s) ||
        /^(true|false|null|yes|no|on|off|~|-?\d+(\.\d+)?)$/i.test(s)) {
      return JSON.stringify(s);
    }
    return s;
  }

  function dumpYaml(val, indent) {
    indent = indent || 0;
    var pad = new Array(indent + 1).join(" ");
    if (Array.isArray(val)) {
      if (!val.length) return "[]";
      return val.map(function (item) {
        if (isPlainObject(item)) {
          var keys = Object.keys(item);
          if (!keys.length) return pad + "- {}";
          return keys.map(function (k, idx) {
            var prefix = idx === 0 ? pad + "- " : pad + "  ";
            var v = item[k];
            if ((isPlainObject(v) && Object.keys(v).length) || (Array.isArray(v) && v.length)) {
              return prefix + k + ":\n" + dumpYaml(v, indent + 4);
            }
            return prefix + k + ": " + (Array.isArray(v) ? "[]" : (isPlainObject(v) ? "{}" : yamlScalar(v)));
          }).join("\n");
        }
        if (Array.isArray(item) && item.length) return pad + "-\n" + dumpYaml(item, indent + 2);
        return pad + "- " + (Array.isArray(item) ? "[]" : yamlScalar(item));
      }).join("\n");
    }
    if (isPlainObject(val)) {
      var ks = Object.keys(val);
      if (!ks.length) return "{}";
      return ks.map(function (k) {
        var v = val[k];
        if ((isPlainObject(v) && Object.keys(v).length) || (Array.isArray(v) && v.length)) {
          return pad + k + ":\n" + dumpYaml(v, indent + 2);
        }
        return pad + k + ": " + (Array.isArray(v) ? "[]" : (isPlainObject(v) ? "{}" : yamlScalar(v)));
      }).join("\n");
    }
    return pad + yamlScalar(val);
  }

  function plan(bundle, answers) {
    var pspec = bundle.plan || {};
    var wantsYaml = Boolean(pspec.yaml);
    var values = baseValues(bundle, answers);
    var hasCfg = wantsYaml || Boolean((bundle.config_rules || []).length) ||
      (bundle.steps || []).some(function (s) { return s.generator === "config" || Boolean(s.preset); });
    var doc = hasCfg ? configDocument(bundle, answers) : null;
    var ctx = Object.assign({}, values, doc ? Object.assign({ __doc__: doc }, flatten(doc)) : {});
    var resolvedAct = resolveAction(bundle, ctx);

    var yamlText = "";
    if (wantsYaml && doc) {
      yamlText = dumpYaml(doc, 0) + "\n";
      ctx._yaml_lines = yamlText.trim().split("\n").length;
    }
    var cmds = (resolvedAct.commands || []).filter(function (c) { return Boolean(c.cmd); });
    ctx._command_names = cmds.map(function (c) { return c.cmd; }).join(", ");
    ctx._action = resolvedAct;

    var lines = [];
    (pspec.lines || []).forEach(function (entry) {
      if (isPlainObject(entry)) {
        if (!testCondition(entry.when, ctx)) return;
        lines.push(String(substitute(entry.text || "", ctx)));
      } else {
        lines.push(String(substitute(entry, ctx)));
      }
    });
    if (!lines.length) lines.push("No action declared by this wizard");

    var result = {
      id: bundle.id,
      title: bundle.title || bundle.id,
      action: resolvedAct.kind,
      actionPayload: resolvedAct,
      lines: lines,
      errors: validate(bundle, answers)
    };
    if (wantsYaml) { result.config = doc; result.yaml = yamlText; }
    if (pspec.name) result.name = substitute(pspec.name, ctx);
    if (pspec.project) result.project = substitute(pspec.project, ctx);
    if (resolvedAct.commands) { result.commands = cmds; result.files = resolvedAct.files || []; }
    if (resolvedAct.container !== undefined) result.container = resolvedAct.container;
    return result;
  }

  var Engine = {
    parseStringList: parseStringList,
    coerce: coerce,
    substitute: substitute,
    testCondition: testCondition,
    isRequired: isRequired,
    baseValues: baseValues,
    visibleSteps: visibleSteps,
    validate: validate,
    validateStepFields: validateStepFields,
    configDocument: configDocument,
    resolveAction: resolveAction,
    dumpYaml: dumpYaml,
    plan: plan
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = Engine;
    return;
  }
  root.MatformerWizardEngine = Engine;

  // ── Lightweight DOM helpers & YAML syntax coloring ────────────────────────────────────────
  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function el(tag, attrs, children) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) return;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k === "html") node.innerHTML = v;
        else if (k.indexOf("on") === 0 && typeof v === "function") node.addEventListener(k.slice(2), v);
        else if (v === true) node.setAttribute(k, "");
        else node.setAttribute(k, String(v));
      });
    }
    (children || []).forEach(function (c) {
      if (c === null || c === undefined || c === false) return;
      node.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return node;
  }

  function highlightYaml(text) {
    function valHtml(val) {
      var trimmed = val.replace(/^\s+/, "");
      var gap = val.slice(0, val.length - trimmed.length);
      var t = trimmed.replace(/\s+$/, "");
      if (!t) return esc(val);
      var cls = "y-str";
      if (t === "true" || t === "false") cls = "y-bool";
      else if (t === "null") cls = "y-null";
      else if (/^-?\d+(\.\d+)?$/.test(t)) cls = "y-num";
      else if (t[0] === "[" || t[0] === "{") cls = "y-flow";
      return esc(gap) + '<span class="' + cls + '">' + esc(t) + "</span>";
    }
    return String(text).replace(/\n$/, "").split("\n").map(function (line) {
      var m = line.match(KEY_RE);
      if (m) return esc(m[1] + m[2]) + '<span class="y-key">' + esc(m[3]) + "</span>" + esc(m[4]) + valHtml(m[5] + m[6]);
      var b = line.match(BARE_RE);
      if (b) return esc(b[1] + b[2]) + '<span class="y-key">' + esc(b[3]) + "</span>" + esc(b[4]);
      return valHtml(line);
    }).join("\n");
  }

  function copyText(text, btn, doneLabel) {
    var orig = btn.textContent;
    var finish = function () {
      btn.textContent = doneLabel || "Copied";
      setTimeout(function () { btn.textContent = orig; }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(finish, finish);
    } else {
      var ta = el("textarea", { style: "position:fixed;left:-9999px" });
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand("copy"); } catch (e) {}
      document.body.removeChild(ta);
      finish();
    }
  }

  function downloadFile(filename, text, mime) {
    var blob = new Blob([text], { type: mime || "text/plain" });
    var a = el("a", { href: URL.createObjectURL(blob), download: filename });
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 500);
  }

  function normOptions(field) {
    return (field.options || []).map(function (o) {
      return isPlainObject(o) ? { value: o.value, label: o.label != null ? String(o.label) : String(o.value), doc: o.doc || "" }
        : { value: o, label: String(o), doc: "" };
    });
  }

  // ── Interactive Wizard Explorer widget ────────────────────────────────────────────────────
  function initExplorer(container) {
    var scriptEl = document.getElementById(container.getAttribute("data-bundle") || "wizard-bundle");
    if (!scriptEl) return;
    var bundle;
    try { bundle = JSON.parse(scriptEl.textContent); } catch (e) { return; }

    var answers = {};
    var stepIndex = 0;
    var activeTab = (bundle.plan && bundle.plan.yaml) ? "yaml"
      : ((bundle.action && bundle.action.commands) ? "commands" : "action");
    var showAllSteps = false;
    var openAdv = {};

    var stepBar = el("div", { class: "wiz-stepper", role: "tablist" });
    var formPane = el("div", { class: "wiz-form-pane" });
    var previewPane = el("div", { class: "wiz-preview-pane" });
    var grid = el("div", { class: "wiz-workspace" }, [formPane, previewPane]);

    container.innerHTML = "";
    container.appendChild(stepBar);
    container.appendChild(grid);

    function setAnswer(name, val, structural) {
      answers[name] = val;
      if (structural) renderAll();
      else renderPreviewOnly();
    }

    function renderField(field, values) {
      var kind = field.kind || "text";
      var cur = Object.prototype.hasOwnProperty.call(answers, field.name) ? answers[field.name] : field.default;
      var req = isRequired(field, values);
      var opts = normOptions(field);
      var isStructural = kind === "radio" || kind === "bool" || kind === "choice" || Boolean(field.refresh_on_change);

      var head = el("div", { class: "wiz-field-head" }, [
        el("span", { class: "wiz-field-label", text: field.label || field.name }),
        req ? el("span", { class: "wiz-req", text: "required" }) : null,
        el("code", { class: "wiz-field-key", text: field.name })
      ]);

      var ctrl;
      if (kind === "radio" && opts.length) {
        ctrl = el("div", { class: "wiz-radios" }, opts.map(function (o) {
          var checked = String(cur) === String(o.value);
          var input = el("input", {
            type: "radio",
            name: "wiz_" + bundle.id + "_" + field.name,
            value: String(o.value),
            checked: checked,
            onchange: function () { setAnswer(field.name, o.value, true); }
          });
          return el("label", { class: "wiz-radio-card" + (checked ? " selected" : "") }, [
            input,
            el("span", { class: "wiz-radio-body" }, [
              el("strong", { text: o.label }),
              o.doc ? el("small", { text: o.doc }) : null
            ])
          ]);
        }));
      } else if (kind === "bool") {
        var cb = el("input", {
          type: "checkbox",
          checked: Boolean(cur),
          onchange: function () { setAnswer(field.name, cb.checked, true); }
        });
        ctrl = el("label", { class: "wiz-check" }, [cb, el("span", { text: cur ? "Enabled" : "Disabled" })]);
      } else if (kind === "choice" && opts.length && !field.editable) {
        var sel = el("select", {
          onchange: function () {
            var chosen = opts.find(function (o) { return String(o.value) === sel.value; });
            setAnswer(field.name, chosen ? chosen.value : sel.value, true);
          }
        }, opts.map(function (o) {
          return el("option", { value: String(o.value), text: o.label, selected: String(cur) === String(o.value) });
        }));
        ctrl = sel;
      } else if (kind === "textarea" || kind === "json" || kind === "paths") {
        var strVal = (Array.isArray(cur) || isPlainObject(cur)) ? JSON.stringify(cur) : (cur == null ? "" : String(cur));
        var ta = el("textarea", {
          rows: field.rows || (kind === "json" ? 2 : 3),
          placeholder: field.doc || "",
          oninput: function () {
            var v = ta.value;
            if (kind === "paths") v = parseStringList(v);
            setAnswer(field.name, v, false);
          },
          onchange: function () { renderStepperAndErrors(); }
        });
        ta.value = strVal;
        ctrl = ta;
      } else {
        var listId = (opts.length && field.editable) ? ("dl_" + bundle.id + "_" + field.name.replace(/[^\w]/g, "_")) : null;
        var inp = el("input", {
          type: (kind === "int" || kind === "float") ? "number" : "text",
          step: kind === "float" ? "any" : (kind === "int" ? "1" : null),
          value: cur == null ? "" : String(cur),
          list: listId,
          placeholder: field.optional ? "(optional)" : "",
          oninput: function () {
            var raw = inp.value;
            var parsed = (kind === "int" || kind === "float") ? coerce(kind, raw) : raw;
            setAnswer(field.name, parsed === null ? "" : parsed, false);
          },
          onchange: function () {
            if (isStructural) renderAll();
            else renderStepperAndErrors();
          }
        });
        if (listId) {
          var dl = el("datalist", { id: listId }, opts.map(function (o) { return el("option", { value: String(o.value) }); }));
          ctrl = el("div", null, [inp, dl]);
        } else {
          ctrl = inp;
        }
      }

      return el("div", { class: "wiz-field kind-" + kind }, [
        head,
        ctrl,
        field.doc ? el("div", { class: "wiz-field-doc", text: field.doc }) : null
      ]);
    }

    function renderStepBody(pair, values) {
      var step = pair.step;
      var vis = pair.fields.filter(function (f) { return testCondition(f.when, values); });
      var focused = vis.filter(function (f) { return !f.advanced; });
      var advanced = vis.filter(function (f) { return f.advanced; });

      var body = el("div", { class: "wiz-step-card" }, [
        el("div", { class: "wiz-step-header" }, [
          el("h3", { text: step.title || step.id }),
          step.description ? el("p", { class: "muted", text: step.description }) : null
        ]),
        el("div", { class: "wiz-fields" }, focused.map(function (f) { return renderField(f, values); }))
      ]);

      if (advanced.length) {
        var det = el("details", {
          class: "wiz-advanced",
          open: Boolean(openAdv[step.id]),
          ontoggle: function () { openAdv[step.id] = det.open; }
        }, [
          el("summary", { text: "Advanced options (" + advanced.length + ")" }),
          el("div", { class: "wiz-fields" }, advanced.map(function (f) { return renderField(f, values); }))
        ]);
        body.appendChild(det);
      }
      return body;
    }

    function renderStepperAndErrors() {
      var values = baseValues(bundle, answers);
      var visSteps = visibleSteps(bundle, values);
      if (stepIndex >= visSteps.length) stepIndex = Math.max(0, visSteps.length - 1);

      stepBar.innerHTML = "";
      visSteps.forEach(function (pair, idx) {
        var errs = validateStepFields(pair.step, pair.fields, answers, values);
        var cls = "wiz-step-pill" + (!showAllSteps && idx === stepIndex ? " active" : "") + (errs.length ? " has-missing" : "");
        stepBar.appendChild(el("button", {
          type: "button",
          class: cls,
          title: errs.length ? ("Missing: " + errs.join(", ")) : (pair.step.title || pair.step.id),
          onclick: function () { showAllSteps = false; stepIndex = idx; renderAll(); }
        }, [
          el("span", { class: "wiz-step-num", text: String(idx + 1) }),
          el("span", { text: pair.step.title || pair.step.id })
        ]));
      });

      var toggleBtn = el("button", {
        type: "button",
        class: "wiz-step-pill wiz-mode-btn" + (showAllSteps ? " active" : ""),
        text: showAllSteps ? "Step-by-step" : "All steps",
        onclick: function () { showAllSteps = !showAllSteps; renderAll(); }
      });
      var resetBtn = el("button", {
        type: "button",
        class: "wiz-step-pill wiz-reset-btn",
        text: "Reset",
        onclick: function () { answers = {}; stepIndex = 0; openAdv = {}; renderAll(); }
      });
      stepBar.appendChild(el("span", { class: "wiz-stepper-spacer" }));
      stepBar.appendChild(toggleBtn);
      stepBar.appendChild(resetBtn);
    }

    function renderPreviewOnly() {
      var res = plan(bundle, answers);
      previewPane.innerHTML = "";

      // Status & plan summary
      var ok = !res.errors.length;
      var badge = el("span", {
        class: "wiz-badge " + (ok ? "ok" : "warn"),
        text: ok ? "Ready" : (res.errors.length + " required field" + (res.errors.length === 1 ? "" : "s") + " missing")
      });

      var summaryBox = el("div", { class: "wiz-summary" }, [
        el("div", { class: "wiz-summary-head" }, [
          el("strong", { text: "Execution plan" }),
          badge
        ]),
        el("ul", { class: "wiz-plan-lines" }, res.lines.map(function (ln) { return el("li", { text: ln }); })),
        !ok ? el("div", { class: "wiz-errors" }, [
          el("strong", { text: "Validation: " }),
          document.createTextNode(res.errors.join("; "))
        ]) : null
      ]);
      previewPane.appendChild(summaryBox);

      // Build available artifact tabs
      var tabs = [];
      if (res.yaml) {
        tabs.push({
          id: "yaml",
          label: "YAML config",
          text: res.yaml,
          filename: (res.name || bundle.id).replace(/[^A-Za-z0-9_.-]+/g, "-") + ".yaml",
          mime: "text/yaml",
          render: function () {
            return el("pre", { class: "yaml-view" }, [el("code", { html: highlightYaml(res.yaml) })]);
          }
        });
      }
      if (res.commands) {
        var cmdText = res.commands.map(function (c) {
          var argKeys = c.args ? Object.keys(c.args) : [];
          return "mdat> " + c.cmd + (argKeys.length ? " " + JSON.stringify(c.args) : "");
        }).join("\n");
        tabs.push({
          id: "commands",
          label: "MDAT commands (" + res.commands.length + ")",
          text: cmdText,
          filename: bundle.id + "-commands.txt",
          render: function () {
            var wrap = el("div", { class: "wiz-cmds-wrap" });
            wrap.appendChild(el("pre", { class: "wiz-code-box" }, [el("code", { text: cmdText || "(no commands)" })]));
            (res.files || []).forEach(function (f) {
              var body = typeof f.content === "string" ? f.content : JSON.stringify(f.content, null, 2);
              wrap.appendChild(el("div", { class: "wiz-gen-file" }, [
                el("div", { class: "wiz-gen-file-head" }, [
                  el("span", { text: "Generated file: " + f.id + "." + (f.suffix || "json") })
                ]),
                el("pre", { class: "wiz-code-box" }, [el("code", { text: body })])
              ]));
            });
            return wrap;
          }
        });
      }

      var actionJson = JSON.stringify({ method: "wizard.submit", params: { id: bundle.id, answers: answers }, resolved_action: res.actionPayload }, null, 2);
      tabs.push({
        id: "action",
        label: "RPC & CLI",
        text: actionJson,
        filename: bundle.id + "-action.json",
        mime: "application/json",
        render: function () {
          var cliCmd = "matformer wizard " + bundle.id;
          return el("div", { class: "wiz-rpc-wrap" }, [
            el("div", { class: "wiz-cli-hint" }, [
              el("span", { class: "muted", text: "Interactive CLI: " }),
              el("code", { text: cliCmd })
            ]),
            el("pre", { class: "wiz-code-box" }, [el("code", { text: actionJson })])
          ]);
        }
      });

      if (!tabs.some(function (t) { return t.id === activeTab; })) activeTab = tabs[0].id;
      var currentTab = tabs.find(function (t) { return t.id === activeTab; }) || tabs[0];

      var tabRow = el("div", { class: "wiz-tabs" }, tabs.map(function (t) {
        return el("button", {
          type: "button",
          class: "wiz-tab" + (t.id === activeTab ? " active" : ""),
          text: t.label,
          onclick: function () { activeTab = t.id; renderPreviewOnly(); }
        });
      }));

      var copyBtn = el("button", {
        type: "button",
        class: "wiz-action-btn",
        text: "Copy",
        onclick: function () { copyText(currentTab.text, copyBtn); }
      });
      var dlBtn = el("button", {
        type: "button",
        class: "wiz-action-btn",
        text: "Download",
        onclick: function () { downloadFile(currentTab.filename, currentTab.text, currentTab.mime); }
      });

      var toolbar = el("div", { class: "wiz-artifact-bar" }, [tabRow, el("div", { class: "wiz-artifact-actions" }, [copyBtn, dlBtn])]);
      previewPane.appendChild(el("div", { class: "wiz-artifact-card" }, [toolbar, currentTab.render()]));
    }

    function renderAll() {
      var values = baseValues(bundle, answers);
      var visSteps = visibleSteps(bundle, values);
      if (stepIndex >= visSteps.length) stepIndex = Math.max(0, visSteps.length - 1);

      renderStepperAndErrors();
      formPane.innerHTML = "";
      if (showAllSteps) {
        visSteps.forEach(function (pair) { formPane.appendChild(renderStepBody(pair, values)); });
      } else if (visSteps[stepIndex]) {
        formPane.appendChild(renderStepBody(visSteps[stepIndex], values));
        var nav = el("div", { class: "wiz-step-nav" }, [
          el("button", {
            type: "button",
            class: "wiz-nav-btn",
            disabled: stepIndex === 0,
            text: "\u2190 Previous",
            onclick: function () { if (stepIndex > 0) { stepIndex -= 1; renderAll(); } }
          }),
          el("span", { class: "muted wiz-step-counter", text: "Step " + (stepIndex + 1) + " of " + visSteps.length }),
          el("button", {
            type: "button",
            class: "wiz-nav-btn primary",
            disabled: stepIndex >= visSteps.length - 1,
            text: "Next \u2192",
            onclick: function () { if (stepIndex < visSteps.length - 1) { stepIndex += 1; renderAll(); } }
          })
        ]);
        formPane.appendChild(nav);
      }
      renderPreviewOnly();
    }

    renderAll();
  }

  // ── Catalog index search & category chip filter ───────────────────────────────────────────
  function initCatalogFilter(bar) {
    var input = bar.querySelector(".wiz-search");
    var chips = Array.prototype.slice.call(bar.querySelectorAll(".wiz-cat-chip"));
    var sections = Array.prototype.slice.call(document.querySelectorAll(".wiz-cat-section"));
    var activeCat = "all";

    function apply() {
      var q = (input ? input.value : "").trim().toLowerCase();
      sections.forEach(function (sec) {
        var cat = sec.getAttribute("data-category");
        var catMatch = activeCat === "all" || cat === activeCat;
        var anyVisible = false;
        Array.prototype.slice.call(sec.querySelectorAll(".wiz-card")).forEach(function (card) {
          var hay = (card.getAttribute("data-search") || "").toLowerCase();
          var show = catMatch && (!q || hay.indexOf(q) >= 0);
          card.hidden = !show;
          if (show) anyVisible = true;
        });
        sec.hidden = !anyVisible;
      });
    }

    if (input) input.addEventListener("input", apply);
    chips.forEach(function (chip) {
      chip.addEventListener("click", function () {
        activeCat = chip.getAttribute("data-category") || "all";
        chips.forEach(function (c) { c.classList.toggle("active", c === chip); });
        apply();
      });
    });
  }

  function start() {
    document.querySelectorAll(".wizard-explorer").forEach(initExplorer);
    document.querySelectorAll(".wiz-filter-bar").forEach(initCatalogFilter);
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
    else start();
  }
})(typeof window !== "undefined" ? window : globalThis);
