(() => {
  "use strict";

  const input = document.querySelector("#glossary-search");
  const status = document.querySelector("#glossary-status");
  const items = Array.from(document.querySelectorAll(".glossary-item"));
  if (!input || !status || items.length === 0) return;

  const normalize = (value) => value.normalize("NFKC").toLocaleLowerCase("ja").trim();
  const searchable = new Map(
    items.map((item) => [item, normalize(`${item.dataset.terms || ""} ${item.textContent}`)]),
  );

  const update = () => {
    const query = normalize(input.value);
    let visible = 0;
    for (const item of items) {
      const match = !query || searchable.get(item).includes(query);
      item.hidden = !match;
      if (match) visible += 1;
      if (query && match && !item.open) {
        item.dataset.searchOpened = "true";
        item.open = true;
      } else if (!query && item.dataset.searchOpened === "true") {
        item.open = false;
        delete item.dataset.searchOpened;
      }
    }
    status.textContent = query ? `${visible} / ${items.length}語が一致` : `${items.length}語を表示`;
  };

  const openHashTarget = () => {
    if (!location.hash || location.hash === "#") return;
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const target = document.getElementById(id);
    if (target?.classList.contains("glossary-item")) {
      input.value = "";
      update();
      target.open = true;
      target.hidden = false;
    }
  };

  input.addEventListener("input", update);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && input.value) {
      input.value = "";
      update();
    }
  });
  window.addEventListener("hashchange", openHashTarget);
  openHashTarget();
  update();
})();
