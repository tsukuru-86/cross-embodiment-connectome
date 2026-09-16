(() => {
  "use strict";

  const input = document.querySelector("#term-search");
  const status = document.querySelector("#term-status");
  const expandButton = document.querySelector("#expand-all");
  const collapseButton = document.querySelector("#collapse-all");
  const terms = Array.from(document.querySelectorAll(".term"));
  if (!input || !status || terms.length === 0) return;

  const normalize = (value) => value.normalize("NFKC").toLocaleLowerCase("ja").trim();
  const index = new Map(terms.map((term) => [term, normalize(`${term.dataset.terms || ""} ${term.textContent}`)]));

  const update = () => {
    const query = normalize(input.value);
    let visible = 0;
    for (const term of terms) {
      const matches = !query || index.get(term).includes(query);
      term.hidden = !matches;
      if (matches) visible += 1;
      if (query && matches && !term.open) {
        term.dataset.searchOpened = "true";
        term.open = true;
      } else if (!query && term.dataset.searchOpened === "true") {
        term.open = false;
        delete term.dataset.searchOpened;
      }
    }
    status.value = query ? `${visible} / ${terms.length} 語が一致` : `${terms.length} 語を表示`;
    status.textContent = status.value;
  };

  const setVisibleOpen = (open) => {
    for (const term of terms) if (!term.hidden) term.open = open;
  };

  input.addEventListener("input", update);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && input.value) {
      input.value = "";
      update();
    }
  });
  expandButton?.addEventListener("click", () => setVisibleOpen(true));
  collapseButton?.addEventListener("click", () => setVisibleOpen(false));

  const openHashTarget = () => {
    if (!location.hash || location.hash === "#") return;
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    if (target?.classList.contains("term")) {
      input.value = "";
      update();
      target.hidden = false;
      target.open = true;
    }
  };
  window.addEventListener("hashchange", openHashTarget);
  update();
  openHashTarget();
})();
