// Ctrl+B (Cmd+B on macOS) toggles the primary sidebar, like an editor.
document.addEventListener("keydown", (event) => {
  if (!(event.ctrlKey || event.metaKey) || event.altKey || event.key.toLowerCase() !== "b") return;
  const target = event.target;
  if (target && (target.isContentEditable || /^(input|textarea|select)$/i.test(target.tagName))) return;
  const collapse = document.querySelector("#pst-collapse-sidebar-button");
  const drawer = document.querySelector(".bd-header .primary-toggle");
  const button = collapse && collapse.offsetParent !== null ? collapse : drawer;
  if (!button) return;
  event.preventDefault();
  button.click();
});
document.addEventListener("DOMContentLoaded", () => {
  const collapse = document.querySelector("#pst-collapse-sidebar-button");
  if (collapse) collapse.title = "Toggle the sidebar (Ctrl+B)";
});

// The theme pins the primary sidebar below a fixed header height and sizes
// it to the rest of the viewport. This header is taller than that, and the
// announcement bar sits above it until scrolled away, so measure where the
// header actually ends and let the stylesheet place the sidebar under it.
(() => {
  const root = document.documentElement;
  const update = () => {
    const header = document.querySelector(".bd-header");
    if (!header) return;
    const bottom = Math.max(0, Math.round(header.getBoundingClientRect().bottom));
    root.style.setProperty("--pp-sidebar-top", `${bottom}px`);
  };
  document.addEventListener("DOMContentLoaded", update);
  window.addEventListener("resize", update);
  window.addEventListener("scroll", update, { passive: true });
})();

// Remember whether the reader collapsed the sidebar, and restore that on the
// next page. The theme's own handler toggles the collapse; this only records
// the choice and replays it once the handler is installed.
(() => {
  const KEY = "pp-sidebar-collapsed";
  const read = () => { try { return localStorage.getItem(KEY) === "1"; } catch { return false; } };
  const write = (collapsed) => { try { localStorage.setItem(KEY, collapsed ? "1" : "0"); } catch {} };
  window.addEventListener("load", () => {
    const button = document.querySelector("#pst-collapse-sidebar-button");
    const sidebar = document.querySelector(".bd-sidebar-primary");
    if (!button || !sidebar) return;
    // Capture phase: runs before the theme's handler, so the attribute still
    // shows the state being left.
    button.addEventListener("click", () => write(button.getAttribute("aria-expanded") !== "false"), true);
    if (read() && button.getAttribute("aria-expanded") !== "false") {
      // Collapse the way the theme does under prefers-reduced-motion: pin
      // each item's width, add the class, and mark the button collapsed.
      // Its later expand click then behaves as on any collapsed sidebar.
      Array.from(sidebar.children).forEach((child) => {
        child.style.width = `${child.getBoundingClientRect().width}px`;
      });
      sidebar.style.transition = "none";
      sidebar.classList.add("pst-squeeze");
      button.setAttribute("aria-expanded", "false");
      button.dataset.busy = "false";
      document.documentElement.classList.remove("pp-sidebar-collapsed");
      requestAnimationFrame(() => requestAnimationFrame(() => { sidebar.style.transition = ""; }));
    }
  });
})();

// A name in code can be longer than the line, above all on a phone. Let it
// break between its parts. Only then does the stylesheet break it inside a word.
document.addEventListener("DOMContentLoaded", () => {
  const all = (selector) => Array.from(document.querySelectorAll(selector));
  const gap = () => document.createElement("wbr");
  const places = new RegExp([
    /(?<=[\w)\]]\.)(?=[A-Za-z_])/, // after a dot
    /(?<=[A-Za-z\d]_)(?=[A-Za-z\d])/, // after an underscore
    /(?<=\/|::)(?=\w)/, // after a slash or a double colon
    /(?<=[([=])(?=[^)\].,\s])/, // after a bracket or an equals sign
    /(?<=[a-z\d])(?=[A-Z])/, // before a capital
  ].map((place) => place.source).join("|"));
  const split = (name) => name.replaceChildren(
    ...name.textContent.split(places).flatMap((part, i) => (i ? [gap(), part] : [part])));
  // The title of an API page, at its top and in the links between pages: after
  // each dot.
  all(".bd-article h1, .prev-next-title").forEach((title) => {
    const name = title.firstChild;
    if (name?.nodeType !== Node.TEXT_NODE || !/^\w+(\.\w+)+$/.test(name.data.trim())) return;
    name.replaceWith(...name.data.trim().split(/(?<=\.)/).flatMap((word) => {
      const part = document.createElement("span");
      part.className = "pre";
      part.textContent = word;
      return [part, gap()];
    }));
  });
  // Between the parts of a signature.
  all(".sig-prename, .sig-name + .sig-paren").forEach((part) => part.after(gap()));
  all(".sig .default_value").forEach((value) => value.before(gap()));
  all(".bd-toc .pre").forEach(split);
  // Elsewhere, only inside a name that is longer than a whole line, or in a
  // table that is wider than the page.
  const names = ".bd-article :is(code, .sig, h1) .pre, .prev-next-title .pre, .field-list :is(strong, em)";
  const tooWide = (name) => {
    const table = name.closest("table");
    if (table) return table.offsetWidth > table.parentElement.clientWidth;
    const line = name.closest("p, dt, dd, li, h1, h2, h3, h4");
    return line && name.offsetWidth > line.clientWidth - 16;
  };
  // Long names first: the shorter ones in the same table can often stay whole then.
  const fit = () => [30, 0].forEach((length) => all(names)
    .filter((name) => !name.children.length && name.textContent.length > length && tooWide(name))
    .forEach(split));
  // The widths are right only once the fonts have loaded.
  window.addEventListener("load", () => document.fonts.ready.then(fit));
  window.addEventListener("resize", fit);
  document.addEventListener("toggle", fit, true);
});

// Keep a short piece of code, such as the state (0, 1, 1), on one line.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".bd-article code.literal").forEach((code) => {
    if (code.textContent.length <= 20 && !code.closest("table")) code.style.whiteSpace = "nowrap";
  });
});

// Keep a comma or period, and the rest of "Φ-structure", on the line of the
// formula before it.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".bd-article span.math").forEach((formula) => {
    const text = formula.nextSibling;
    const mark = text?.nodeType === Node.TEXT_NODE && text.data.match(/^(?:-\p{L}+)?[,.;:!?)\]’”]*/u)?.[0];
    if (!mark) return;
    const both = document.createElement("span");
    both.style.whiteSpace = "nowrap";
    formula.before(both);
    text.data = text.data.slice(mark.length);
    both.append(formula, mark);
  });
});

// The preview of a link is created when the reader points at the link, so MathJax
// hasn't seen its formulas. Typeset them then. A page without formulas of its own
// loads MathJax only for the first preview that needs it.
(() => {
  const source = document.currentScript.dataset.mathjax;
  const load = () => new Promise((resolve, reject) => {
    window.MathJax = { startup: { typeset: false } };
    const script = document.createElement("script");
    script.src = source;
    script.onload = () => resolve(window.MathJax.startup.promise);
    script.onerror = reject;
    document.head.append(script);
  });
  let ready;
  const typeset = async (preview) => {
    const formulas = Array.from(preview.popper.querySelectorAll(".math"))
      .filter((formula) => !formula.querySelector("mjx-container"));
    if (!formulas.length) return;
    const show = (visibility) => formulas.forEach((formula) => { formula.style.visibility = visibility; });
    show("hidden");
    try {
      await (ready ??= window.MathJax?.startup?.promise ?? load());
      await window.MathJax.typesetPromise(formulas);
      preview.popperInstance?.update();
    } catch {
      // Without MathJax, for example offline, the source of the formula stays.
    }
    show("");
  };
  document.addEventListener("DOMContentLoaded", () => window.tippy?.setDefaultProps({ onShow: typeset }));
})();

// The search results quote pages as plain text. Write the symbols in formulas as
// characters there, and leave out the formulas that need more than that.
document.addEventListener("DOMContentLoaded", () => {
  if (typeof Search === "undefined") return;
  const symbols = { varphi: "φ", Phi: "Φ", theta: "θ", tau: "τ", times: "×", ge: "≥", le: "≤" };
  const plain = (formula) => {
    const text = formula.slice(2, -2)
      .replace(/\\mathcal\{A\}/g, "𝒜")
      .replace(/\\math(?:it|rm)\{(\w+)\}/g, "$1")
      .replace(/\\([A-Za-z]+)/g, (command, name) => symbols[name] ?? command)
      .replace(/φ_s/g, "φₛ");
    return /[\\{]/.test(text) ? "…" : text;
  };
  const { htmlToText } = Search;
  Search.htmlToText = (page, anchor) => htmlToText(page
    .replace(/<span class="math[^>]*>([^<]*)<\/span>/g, (_, formula) => plain(formula))
    .replace(/<div class="math[^]*?<\/div>/g, "…"), anchor);
});

// Colab opens in its own tab; the notebook page stays where the reader was.
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll('a[href*="colab.research.google.com"]').forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener";
  });
});
