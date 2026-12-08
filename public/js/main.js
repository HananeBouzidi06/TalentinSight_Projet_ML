// Animations légères, compteurs et formulaires de simulation
document.addEventListener("DOMContentLoaded", () => {
  const pre = document.getElementById("ti-preloader");
  document.body.classList.add("ti-enter");

  const navEntry = performance.getEntriesByType && performance.getEntriesByType("navigation")[0];
  const isReload = navEntry
    ? navEntry.type === "reload"
    : (performance.navigation && performance.navigation.type === 1);

  const isInternalNav = sessionStorage.getItem("ti_internal_nav") === "1";
  if (isInternalNav) {
    sessionStorage.removeItem("ti_internal_nav");
  }

  const showPreloader = isReload || !isInternalNav;

  const hideNow = () => {
    if (!pre) return;
    pre.style.transition = "none";
    pre.classList.add("done");
    requestAnimationFrame(() => {
      pre.style.transition = "";
    });
  };

  const hideSmooth = () => {
    if (pre && !pre.classList.contains("done")) {
      pre.classList.add("done");
    }
  };

  if (!showPreloader) {
    hideNow();
  } else {
    window.addEventListener("load", () => setTimeout(hideSmooth, 750));
    setTimeout(hideSmooth, 2000);
  }

  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.08 });
  document.querySelectorAll(".reveal").forEach((el, idx) => {
    el.style.transitionDelay = `${Math.min(idx * 45, 240)}ms`;
    io.observe(el);
  });

  document.querySelectorAll(".sidebar nav a[href]").forEach(a => {
    a.addEventListener("click", ev => {
      const href = a.getAttribute("href");
      if (!href || href.startsWith("#") || a.target === "_blank" || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
      ev.preventDefault();
      sessionStorage.setItem("ti_internal_nav", "1");
      document.body.classList.add("ti-leave");
      setTimeout(() => { window.location.href = href; }, 140);
    });
  });

  window.addEventListener("pageshow", () => {
    document.body.classList.remove("ti-leave");
  });

  document.querySelectorAll("[data-count]").forEach(el => {
    const end = +el.dataset.count, t0 = performance.now();
    const tick = t => { const p = Math.min((t - t0) / 900, 1); el.textContent = Math.round(end * p); if (p < 1) requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });

  document.querySelectorAll('input[type="range"]').forEach(r => {
    const out = r.parentElement.querySelector("output");
    r.addEventListener("input", () => out.textContent = (+r.value).toFixed(1));
  });

  const fmt = n => n.toLocaleString("fr-FR").replace(/\u202f|\u00a0/g, " ");
  document.querySelectorAll("form[data-predict]").forEach(form => {
    form.addEventListener("submit", async e => {
      e.preventDefault();
      const box = document.querySelector(form.dataset.target), full = form.dataset.mode === "full";
      box.className = "result-box";
      box.textContent = "Calcul en cours…";
      try {
        const resp = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(Object.fromEntries(new FormData(form))) });
        const d = await resp.json();
        if (!resp.ok) { box.className = "result-box show error"; box.textContent = "⚠️ " + d.error; return; }
        box.textContent = "";
        const add = (cls, html) => { const div = document.createElement("div"); div.className = cls; div.innerHTML = html; box.appendChild(div); return div; };
        add("res-card salary", `<span>Salaire mensuel estimé</span><b>${fmt(d.salary)} MAD</b>`);
        if (full) {
          const p = d.proba, risk = p === null ? (d.attrition ? "high" : "low") : p >= 0.6 ? "high" : p >= 0.4 ? "mid" : "low";
          const label = d.attrition ? "Risque de départ" : "Reste probablement";
          add(`res-card risk ${risk}`, `<span>Prédiction d'attrition (${d.model})</span><b>${label}</b>` +
            (p !== null ? `<div class="bar"><i style="width:${Math.round(p * 100)}%"></i></div><small>Probabilité d'attrition : ${(p * 100).toFixed(0)}%</small>` : "<small>Probabilité non disponible pour ce modèle.</small>"));
          const ex = add("res-card explain", `<span>Explication</span><p></p><ul></ul><small>Prédiction expérimentale : à ne pas utiliser seule pour décider.</small>`);
          ex.querySelector("p").textContent = d.explanation;
          d.notes.forEach(n => { const li = document.createElement("li"); li.textContent = n; ex.querySelector("ul").appendChild(li); });
        }
        box.classList.add("show");
      } catch (err) { box.className = "result-box show error"; box.textContent = "⚠️ Erreur de communication avec le serveur."; }
    });
  });
});
