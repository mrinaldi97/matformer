// Progressive enhancement for the Matformer documentation.
// Without JavaScript every page remains fully readable: all <details open> sections stay open,
// YAML blocks show the complete highlighted defaults, and theme defaults cleanly to light.
(function () {
  "use strict";

  var THEME_KEY = "matformer-theme";
  var STYLE_KEY = "matformer-style";
  var WN_PREFIX = "__mfdoc:";
  var KEY = /^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)(\s+)(.*)$/;
  var BARE = /^(\s*)((?:- )?)([A-Za-z_][\w.-]*)(:)\s*$/;

  function escapeHtml(value) {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // ------------------------------------------------------------------ Cross-page preference storage
  // Modern browsers isolate localStorage and wipe window.name across file:// pages (each file is
  // treated as a distinct opaque origin). To guarantee 100% persistence on BOTH http(s):// and
  // local file:// browsing, we persist to localStorage + window.name AND propagate non-default
  // theme/style via URL query params (?theme=dark&style=...) across internal .html links on file://.

  function currentPrefs() {
    var root = document.documentElement;
    return {
      theme: root.getAttribute("data-theme") === "dark" ? "dark" : "light",
      style: root.getAttribute("data-style") || "default"
    };
  }

  function buildPrefQuery(prefs) {
    var parts = [];
    if (prefs.theme === "dark") parts.push("theme=dark");
    if (prefs.style && prefs.style !== "default") parts.push("style=" + encodeURIComponent(prefs.style));
    return parts.join("&");
  }

  function isInternalHtmlHref(raw) {
    if (!raw || raw.charAt(0) === "#") return false;
    if (/^(?:https?:|mailto:|tel:|javascript:|data:)/i.test(raw)) return false;
    var pathOnly = raw.split("#")[0].split("?")[0];
    return /\.html?$/i.test(pathOnly);
  }

  function decorateHref(raw, query) {
    var hashIdx = raw.indexOf("#");
    var base = hashIdx >= 0 ? raw.slice(0, hashIdx) : raw;
    var hash = hashIdx >= 0 ? raw.slice(hashIdx) : "";
    var qIdx = base.indexOf("?");
    var path = qIdx >= 0 ? base.slice(0, qIdx) : base;
    return path + (query ? "?" + query : "") + hash;
  }

  function syncLinksAndUrl(prefs) {
    var query = buildPrefQuery(prefs);
    var shouldPropagate = location.protocol === "file:" || location.search.indexOf("theme=") !== -1 || location.search.indexOf("style=") !== -1;

    if (shouldPropagate) {
      document.querySelectorAll("a[href]").forEach(function (a) {
        var raw = a.getAttribute("data-raw-href");
        if (raw === null) {
          raw = a.getAttribute("href") || "";
          if (!isInternalHtmlHref(raw)) return;
          a.setAttribute("data-raw-href", raw);
        }
        a.setAttribute("href", decorateHref(raw, query));
      });

      // Keep current URL in sync so F5 / reload preserves active theme & style too.
      try {
        var nextUrl = location.pathname + (query ? "?" + query : "") + location.hash;
        if (location.pathname + location.search + location.hash !== nextUrl) {
          history.replaceState(null, "", nextUrl);
        }
      } catch (e) {}
    }
  }

  function savePrefs(theme, style) {
    var prefs = { theme: theme || "light", style: style || "default" };
    try {
      if (prefs.theme === "dark") localStorage.setItem(THEME_KEY, "dark");
      else localStorage.removeItem(THEME_KEY);
      if (prefs.style !== "default") localStorage.setItem(STYLE_KEY, prefs.style);
      else localStorage.removeItem(STYLE_KEY);
    } catch (e) {}
    try {
      window.name = WN_PREFIX + JSON.stringify(prefs);
    } catch (e) {}
    syncLinksAndUrl(prefs);
  }

  // Fallback click interceptor for any dynamically inserted internal .html links on file://.
  function initLinkInterceptor() {
    if (location.protocol !== "file:") return;
    document.addEventListener("click", function (event) {
      var a = event.target && event.target.closest ? event.target.closest("a[href]") : null;
      if (!a) return;
      var raw = a.getAttribute("data-raw-href") || a.getAttribute("href") || "";
      if (!isInternalHtmlHref(raw)) return;
      a.setAttribute("data-raw-href", raw);
      a.setAttribute("href", decorateHref(raw, buildPrefQuery(currentPrefs())));
    }, true);
  }

  // ------------------------------------------------------------------ Theme & CSS variation pickers

  function initThemeToggle() {
    var btn = document.getElementById("theme-toggle");
    if (!btn) return;
    var root = document.documentElement;
    var label = btn.querySelector(".theme-label");

    function sync() {
      var dark = root.getAttribute("data-theme") === "dark";
      btn.setAttribute("aria-pressed", dark ? "true" : "false");
      if (label) label.textContent = dark ? "Light" : "Dark";
      btn.title = dark ? "Switch to light theme" : "Switch to dark theme";
    }

    btn.addEventListener("click", function () {
      var nextDark = root.getAttribute("data-theme") !== "dark";
      if (nextDark) root.setAttribute("data-theme", "dark");
      else root.removeAttribute("data-theme");
      var prefs = currentPrefs();
      savePrefs(prefs.theme, prefs.style);
      sync();
    });
    sync();
  }

  function initStylePicker() {
    var select = document.getElementById("style-select");
    if (!select) return;
    var root = document.documentElement;
    var cur = root.getAttribute("data-style") || "default";
    select.value = cur;
    if (!select.value) select.value = "default";
    select.addEventListener("change", function () {
      var val = select.value || "default";
      if (val === "default") root.removeAttribute("data-style");
      else root.setAttribute("data-style", val);
      var prefs = currentPrefs();
      savePrefs(prefs.theme, val);
    });
  }

  // ------------------------------------------------------------------ No-JS-safe collapsible sections

  function openAncestors(element) {
    var node = element;
    while (node) {
      if (node.tagName === "DETAILS") node.open = true;
      node = node.parentElement;
    }
  }

  function openAroundHash() {
    var raw = location.hash ? location.hash.slice(1) : "";
    if (!raw) return;
    var id;
    try { id = decodeURIComponent(raw); } catch (e) { id = raw; }
    var target = document.getElementById(id);
    if (target) {
      openAncestors(target);
      target.scrollIntoView({ block: "start" });
    }
  }

  function initCollapsibles() {
    document.querySelectorAll('details.collapsible[data-collapse="true"]').forEach(function (el) {
      el.open = false;
    });

    document.addEventListener("click", function (event) {
      var link = event.target.closest ? event.target.closest('a[href^="#"]') : null;
      if (!link) return;
      var id = link.getAttribute("href").slice(1);
      if (!id) return;
      var target = document.getElementById(id);
      if (target) openAncestors(target);
    });

    // Clicking a section/category link inside a sidebar <summary> navigates directly without toggling.
    document.querySelectorAll(".nav-section-summary a").forEach(function (a) {
      a.addEventListener("click", function (event) { event.stopPropagation(); });
    });

    openAroundHash();
    window.addEventListener("hashchange", openAroundHash);
  }

  // ------------------------------------------------------------------ Shared live table & group filtering

  function initFilterBars() {
    document.querySelectorAll(".filter-bar[data-filter-for]").forEach(function (bar) {
      var targetId = bar.getAttribute("data-filter-for");
      var target = document.getElementById(targetId);
      if (!target) return;

      var input = bar.querySelector(".filter-input");
      var chips = Array.prototype.slice.call(bar.querySelectorAll(".filter-chip"));
      var status = bar.querySelector(".filter-status");
      var activeTag = "all";

      var isGrouped = target.classList.contains("filter-groups");
      var rows = Array.prototype.slice.call(target.querySelectorAll("tbody tr[data-search]"));
      var groups = isGrouped ? Array.prototype.slice.call(target.querySelectorAll("details.filter-group")) : [];

      groups.forEach(function (g) { g._defaultOpen = g.open; });

      function apply() {
        var q = input ? input.value.trim().toLowerCase() : "";
        var tokens = q ? q.split(/\s+/) : [];
        var shown = 0;

        rows.forEach(function (row) {
          var hay = (row.getAttribute("data-search") || "").toLowerCase();
          var tags = (row.getAttribute("data-tags") || "").split(/\s+/);
          var tagOk = activeTag === "all" || tags.indexOf(activeTag) !== -1;
          var textOk = true;
          for (var i = 0; i < tokens.length; i++) {
            if (hay.indexOf(tokens[i]) === -1) { textOk = false; break; }
          }
          var vis = tagOk && textOk;
          row.hidden = !vis;
          if (vis) shown++;
        });

        if (isGrouped) {
          var filtering = tokens.length > 0 || activeTag !== "all";
          for (var i = groups.length - 1; i >= 0; i--) {
            var grp = groups[i];
            if (!filtering) {
              grp.hidden = false;
              grp.open = grp._defaultOpen;
            } else {
              var grpRows = grp.querySelectorAll("tbody tr[data-search]");
              var anyVisible = false;
              for (var j = 0; j < grpRows.length; j++) {
                if (!grpRows[j].hidden) { anyVisible = true; break; }
              }
              grp.hidden = !anyVisible;
              if (anyVisible) grp.open = true;
            }
          }
        }

        if (status) {
          if (tokens.length || activeTag !== "all") {
            status.textContent = shown + " of " + rows.length;
          } else {
            status.textContent = "";
          }
        }
      }

      if (input) input.addEventListener("input", apply);
      chips.forEach(function (chip) {
        chip.addEventListener("click", function () {
          activeTag = chip.getAttribute("data-filter-tag") || "all";
          chips.forEach(function (c) { c.classList.toggle("active", c === chip); });
          apply();
        });
      });
    });
  }

  // ------------------------------------------------------------------ Right-rail TOC scrollspy

  function initTocSpy() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".toc-list a[href^='#']"));
    if (!links.length || typeof IntersectionObserver === "undefined") return;

    var byId = {};
    var targets = [];
    links.forEach(function (a) {
      var id = a.getAttribute("href").slice(1);
      var el = document.getElementById(id);
      if (el) {
        byId[id] = a;
        targets.push(el);
      }
    });
    if (!targets.length) return;

    var active = null;
    function setActive(id) {
      if (active === id) return;
      active = id;
      links.forEach(function (a) { a.classList.toggle("active", a === byId[id]); });
    }

    var obs = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) setActive(entry.target.id);
      });
    }, { rootMargin: "-72px 0px -70% 0px", threshold: 0 });

    targets.forEach(function (el) { obs.observe(el); });
    setActive(targets[0].id);
  }

  // ------------------------------------------------------------------ YAML editor on dataclass pages

  function valueHtml(value) {
    var trimmed = value.replace(/^\s+/, "");
    var gap = value.slice(0, value.length - trimmed.length);
    var text = trimmed.replace(/\s+$/, "");
    if (!text) return escapeHtml(value);
    var cls = "y-str";
    if (text === "true" || text === "false") cls = "y-bool";
    else if (text === "null") cls = "y-null";
    else if (/^-?\d+(\.\d+)?$/.test(text)) cls = "y-num";
    else if (text.charAt(0) === "[" || text.charAt(0) === "{") cls = "y-flow";
    return escapeHtml(gap) + '<span class="' + cls + '">' + escapeHtml(text) + "</span>";
  }

  function highlight(text) {
    return String(text).replace(/\n$/, "").split("\n").map(function (line) {
      var code = line, comment = "", quote = null;
      for (var i = 0; i < line.length; i++) {
        var ch = line.charAt(i);
        if (quote) { if (ch === quote) quote = null; }
        else if (ch === '"' || ch === "'") quote = ch;
        else if (ch === "#") { code = line.slice(0, i).replace(/\s+$/, ""); comment = line.slice(i); break; }
      }
      var out;
      var m = code.match(KEY);
      var b = code.match(BARE);
      if (m) {
        out = escapeHtml(m[1] + m[2]) + '<span class="y-key">' + escapeHtml(m[3]) + "</span>" +
              escapeHtml(m[4]) + valueHtml(m[5] + m[6]);
      } else if (b) {
        out = escapeHtml(b[1] + b[2]) + '<span class="y-key">' + escapeHtml(b[3]) + "</span>" + escapeHtml(b[4]);
      } else {
        out = valueHtml(code);
      }
      if (comment) out += '<span class="y-com">' + escapeHtml(comment) + "</span>";
      return out;
    }).join("\n");
  }

  function option(label, value) {
    var element = document.createElement("option");
    element.textContent = label;
    element.value = value;
    return element;
  }

  function toYaml(kind, raw) {
    if (kind === "choice" || kind === "text" || kind === "path") return JSON.stringify(raw);
    return raw;
  }

  function initYamlBlock(block) {
    var spec;
    try { spec = JSON.parse(block.getAttribute("data-fields")); } catch (e) { return; }

    var view = block.querySelector(".yaml-view code");
    var rawArea = block.querySelector(".yaml-raw");
    var controls = block.querySelector(".yaml-controls");
    var status = block.querySelector(".yaml-status");
    var actions = block.querySelector(".yaml-actions");

    var defaults = {};
    var values = {};
    spec.fields.forEach(function (field) {
      if (field.name === "type") return;
      defaults[field.name] = field.value;
      values[field.name] = field.value;
    });
    var manual = false;
    var custom = null;

    function text() {
      var lines = [spec.category + ":", "  type: " + spec.variant];
      spec.fields.forEach(function (field) {
        if (field.name === "type") return;
        lines.push("  " + field.name + ": " + values[field.name]);
      });
      return lines.join("\n") + "\n";
    }

    function currentText() {
      if (manual) return rawArea.value;
      return custom !== null ? custom : text();
    }

    function render() {
      var yaml = currentText();
      view.innerHTML = highlight(yaml);
      if (!manual) rawArea.value = yaml;
    }

    function absorb() {
      rawArea.value.split("\n").forEach(function (line) {
        var m = line.match(/^\s+([A-Za-z_][\w.-]*):\s*(.*)$/);
        if (m && Object.prototype.hasOwnProperty.call(values, m[1])) values[m[1]] = m[2].trim();
      });
    }

    function flash(message) {
      status.textContent = message;
      setTimeout(function () { status.textContent = ""; }, 1800);
    }

    spec.fields.forEach(function (field) {
      if (field.name === "type") return;
      var row = document.createElement("label");
      row.className = "yc-row kind-" + field.kind;
      var name = document.createElement("span");
      name.className = "yc-name";
      name.innerHTML = "<code>" + escapeHtml(field.name) + "</code>";
      name.title = (field.doc || "") + "  (" + field.type + ")";
      row.appendChild(name);

      var input;
      if (field.kind === "choice" && field.options && field.options.length) {
        input = document.createElement("select");
        input.appendChild(option("(default: " + field.value + ")", ""));
        input.appendChild(option("null", "\u0000"));
        field.options.forEach(function (opt) { input.appendChild(option(opt, opt)); });
        input.addEventListener("change", function () {
          values[field.name] = input.value === "" ? defaults[field.name]
            : input.value === "\u0000" ? "null" : toYaml("choice", input.value);
          custom = null;
          render();
        });
      } else if (field.kind === "bool") {
        input = document.createElement("select");
        input.appendChild(option("(default: " + field.value + ")", ""));
        input.appendChild(option("true", "true"));
        input.appendChild(option("false", "false"));
        input.addEventListener("change", function () {
          values[field.name] = input.value === "" ? defaults[field.name] : input.value;
          custom = null;
          render();
        });
      } else {
        input = document.createElement(field.kind === "json" ? "textarea" : "input");
        if (field.kind === "int" || field.kind === "float") { input.type = "number"; input.step = "any"; }
        if (field.kind === "json") input.rows = 1;
        input.placeholder = field.value;
        var apply = function () {
          var raw = input.value.trim();
          values[field.name] = raw === "" ? defaults[field.name] : toYaml(field.kind, raw);
          custom = null;
          render();
        };
        input.addEventListener("input", apply);
        input.addEventListener("change", apply);
      }
      row.appendChild(input);
      controls.appendChild(row);
    });

    actions.addEventListener("click", function (event) {
      var action = event.target.getAttribute("data-action");
      if (!action) return;
      if (action === "controls") {
        controls.hidden = !controls.hidden;
        event.target.classList.toggle("active", !controls.hidden);
      } else if (action === "manual") {
        if (manual) { absorb(); custom = rawArea.value; }
        manual = !manual;
        rawArea.hidden = !manual;
        block.querySelector(".yaml-view").hidden = manual;
        event.target.textContent = manual ? "Done editing" : "Manual edit";
        event.target.classList.toggle("active", manual);
        render();
      } else if (action === "copy") {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(currentText()).then(function () {
            flash("copied to clipboard");
          }, function () {
            flash("copy failed");
          });
        }
      } else if (action === "reset") {
        spec.fields.forEach(function (field) { values[field.name] = defaults[field.name]; });
        custom = null;
        manual = false;
        rawArea.hidden = true;
        block.querySelector(".yaml-view").hidden = false;
        var manualButton = actions.querySelector('[data-action="manual"]');
        if (manualButton) {
          manualButton.textContent = "Manual edit";
          manualButton.classList.remove("active");
        }
        controls.querySelectorAll("select").forEach(function (s) { s.value = ""; });
        controls.querySelectorAll("input, textarea").forEach(function (f) { f.value = ""; });
        render();
        flash("restored defaults");
      } else if (action === "download") {
        var blob = new Blob([currentText()], { type: "text/yaml" });
        var link = document.createElement("a");
        link.href = URL.createObjectURL(blob);
        link.download = spec.category + ".yaml";
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        setTimeout(function () { URL.revokeObjectURL(link.href); }, 500);
        flash("downloaded " + spec.category + ".yaml");
      }
    });
  }

  function start() {
    document.documentElement.classList.add("js");
    var prefs = currentPrefs();
    syncLinksAndUrl(prefs);
    initLinkInterceptor();
    initThemeToggle();
    initStylePicker();
    initCollapsibles();
    initFilterBars();
    initTocSpy();
    document.querySelectorAll(".yaml-block[data-fields]").forEach(initYamlBlock);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
})();
