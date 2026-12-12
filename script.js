(() => {
  function setCompare(root, percent) {
    const p = Math.min(100, Math.max(0, percent));
    const beforeWrap = root.querySelector(".compare-before-wrap");
    const handle = root.querySelector(".compare-handle");
    const range = root.querySelector(".compare-range");
    const beforeImg = root.querySelector(".compare-before");
    if (!beforeWrap || !handle) return;

    beforeWrap.style.width = `${p}%`;
    handle.style.left = `${p}%`;
    if (range && String(range.value) !== String(Math.round(p))) {
      range.value = String(Math.round(p));
    }
    if (beforeImg) {
      const full = root.clientWidth || 1;
      beforeImg.style.width = `${full}px`;
      beforeImg.style.height = `${root.clientHeight || 0}px`;
    }
  }

  function initAutoSlide(root, range) {
    if (!root.hasAttribute("data-auto-slide")) return;

    const min = 4;
    const max = 96;
    const periodMs = 8000;
    let start = performance.now();
    let paused = false;
    let resumeTimer = null;
    let raf = 0;

    const tick = (now) => {
      if (!paused) {
        const t = ((now - start) % periodMs) / periodMs;
        // Smooth ping-pong (ease in-out), GeoFix-like continuous reveal
        const wave = 0.5 - 0.5 * Math.cos(t * Math.PI * 2);
        const p = min + (max - min) * wave;
        setCompare(root, p);
      }
      raf = requestAnimationFrame(tick);
    };

    const pause = () => {
      paused = true;
      if (resumeTimer) clearTimeout(resumeTimer);
      resumeTimer = setTimeout(() => {
        paused = false;
        start = performance.now();
      }, 2200);
    };

    range?.addEventListener("pointerdown", pause);
    range?.addEventListener("touchstart", pause, { passive: true });
    range?.addEventListener("input", pause);
    root.addEventListener("pointerdown", pause);

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setCompare(root, 46);
      return;
    }
    raf = requestAnimationFrame(tick);
  }

  function initCompare(root) {
    const range = root.querySelector(".compare-range");
    setCompare(root, range ? Number(range.value) : 50);

    const onInput = () => setCompare(root, Number(range.value));
    range?.addEventListener("input", onInput);
    range?.addEventListener("change", onInput);

    const ro = new ResizeObserver(() => setCompare(root, Number(range?.value || 50)));
    ro.observe(root);

    initAutoSlide(root, range);
  }

  document.querySelectorAll("[data-compare]").forEach(initCompare);

  const viewer = document.querySelector(".scene-viewer");
  if (viewer) {
    const compare = viewer.querySelector(".compare");
    const range = compare.querySelector(".compare-range");
    const buttons = viewer.querySelectorAll(".scene-picker button");
    const number = (n) => String(n).padStart(2, "0");

    buttons.forEach((button, index) => {
      button.addEventListener("click", () => {
        compare.querySelector(".compare-before").src = button.dataset.before;
        compare.querySelector(".compare-after").src = button.querySelector("img").src;
        viewer.querySelector("#scene-title").textContent = button.textContent.trim();
        viewer.querySelector(".scene-count").textContent = `${number(index + 1)} / ${number(buttons.length)}`;
        buttons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
      });
    });

    function updateLabels() {
      const percent = Number(range.value);
      compare.classList.toggle("hide-before", percent < 32);
      compare.classList.toggle("hide-after", percent > 74);
      range.setAttribute("aria-valuetext", `${percent}% dense initialization, ${100 - percent}% 4DGS-Fixer`);
    }
    range.addEventListener("input", updateLabels);
    updateLabels();
  }

  const pipeline = document.querySelector(".pipeline-viewer");
  if (pipeline?.showModal) {
    const viewport = pipeline.querySelector(".pipeline-scroll");
    const sizeButton = pipeline.querySelector("#pipeline-size");
    function setActualSize(enabled) {
      viewport.classList.toggle("actual-size", enabled);
      sizeButton.textContent = enabled ? "Fit to screen" : "Actual size";
      viewport.scrollTo(0, 0);
    }

    document.querySelector("#method .figure-zoom").addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      pipeline.showModal();
      setActualSize(window.matchMedia("(max-width: 720px)").matches);
    });
    sizeButton.addEventListener("click", () => {
      setActualSize(!viewport.classList.contains("actual-size"));
    });
    pipeline.addEventListener("click", (event) => {
      if (event.target === pipeline) pipeline.close();
    });
  }

  const copyBtn = document.getElementById("copy-bib");
  const block = document.getElementById("bibtex-block");
  if (copyBtn && block) {
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(block.textContent.trim());
        copyBtn.textContent = "Copied";
        setTimeout(() => {
          copyBtn.textContent = "Copy citation";
        }, 1400);
      } catch (_) {
        copyBtn.textContent = "Select & copy";
      }
    });
  }
})();
