/* 风格迁移 · 交互
   Everything here is optional enhancement: images and text remain in the HTML. */
(function () {
  "use strict";

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  /* ---------- before / after comparison ---------- */
  var compare = document.querySelector(".compare");
  var compareRange = document.getElementById("compare-range");
  if (compare && compareRange) {
    var setCompare = function (value) {
      var position = clamp(Number(value), 0, 100);
      compare.style.setProperty("--pos", position);
      compareRange.setAttribute("aria-valuetext",
        "原图占 " + Math.round(position) + "%，风格化占 " + (100 - Math.round(position)) + "%");
    };
    compareRange.addEventListener("input", function () {
      setCompare(compareRange.value);
    });
    setCompare(compareRange.value);

    var dragging = false;
    var setFromPointer = function (event) {
      var rect = compare.getBoundingClientRect();
      var value = ((event.clientX - rect.left) / rect.width) * 100;
      compareRange.value = String(clamp(value, 0, 100));
      setCompare(compareRange.value);
    };
    compare.addEventListener("pointerdown", function (event) {
      if (event.pointerType === "touch") return;
      dragging = true;
      compare.setPointerCapture(event.pointerId);
      setFromPointer(event);
      event.preventDefault();
    });
    compare.addEventListener("pointermove", function (event) {
      if (dragging) setFromPointer(event);
    });
    compare.addEventListener("pointerup", function () { dragging = false; });
    compare.addEventListener("pointercancel", function () { dragging = false; });
  }

  /* ---------- frame sliders (trace + style mixing) ---------- */
  var sliderDataNode = document.getElementById("slider-data");
  var sliderData = {};
  if (sliderDataNode) {
    try { sliderData = JSON.parse(sliderDataNode.textContent); } catch (error) { sliderData = {}; }
  }

  document.querySelectorAll("[data-frame-slider]").forEach(function (root) {
    var key = root.getAttribute("data-frame-slider");
    var frames = sliderData[key] || [];
    var range = root.querySelector('input[type="range"]');
    var image = root.querySelector(".slider-stage img");
    var labelNode = root.querySelector("[data-slider-label]");
    var noteNode = root.querySelector("[data-slider-note]");
    if (!range || !image || !frames.length) return;

    var update = function () {
      var index = clamp(Number(range.value), 0, frames.length - 1);
      var frame = frames[index];
      image.src = frame.src;
      image.alt = frame.alt;
      if (labelNode) labelNode.textContent = frame.label;
      if (noteNode) noteNode.textContent = frame.note || "";
      range.setAttribute("aria-valuetext", frame.label + (frame.note ? "，" + frame.note : ""));
    };
    range.min = "0";
    range.max = String(frames.length - 1);
    if (!range.hasAttribute("value")) range.value = String(frames.length - 1);
    range.addEventListener("input", update);
    update();

    // Smooth scrubbing once the images are already needed.
    frames.forEach(function (frame) {
      var preload = new Image();
      preload.src = frame.src;
    });
  });

  /* ---------- gallery filter ---------- */
  var filterButtons = Array.prototype.slice.call(document.querySelectorAll("[data-filter]"));
  var cards = Array.prototype.slice.call(document.querySelectorAll(".art-card"));
  var visibleCount = document.querySelector("[data-visible-count]");

  function visibleCards() {
    return cards.filter(function (card) { return !card.hidden; });
  }

  function applyFilter(filter) {
    cards.forEach(function (card) {
      card.hidden = filter !== "all" && card.getAttribute("data-style") !== filter;
    });
    filterButtons.forEach(function (button) {
      button.setAttribute("aria-pressed", String(button.getAttribute("data-filter") === filter));
    });
    if (visibleCount) visibleCount.textContent = String(visibleCards().length);
    if (lightbox && lightbox.open) {
      prepareLightbox();
    }
  }

  filterButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      applyFilter(button.getAttribute("data-filter"));
    });
  });

  /* ---------- make horizontally scrollable regions keyboard reachable ---------- */
  function markScrollableRegions() {
    document.querySelectorAll("[data-scroll-label]").forEach(function (el) {
      var scrolls = el.scrollWidth > el.clientWidth + 2;
      if (scrolls) {
        el.setAttribute("tabindex", "0");
        el.setAttribute("data-a11y-tabindex", "1");
        if (!el.hasAttribute("role")) {
          el.setAttribute("role", "region");
          el.setAttribute("data-a11y-region", "1");
        }
        if (!el.hasAttribute("aria-label")) {
          el.setAttribute("aria-label", el.getAttribute("data-scroll-label") + "，可横向滚动");
          el.setAttribute("data-a11y-label", "1");
        }
      } else {
        if (el.getAttribute("data-a11y-tabindex") === "1") {
          el.removeAttribute("tabindex");
          el.removeAttribute("data-a11y-tabindex");
        }
        if (el.getAttribute("data-a11y-region") === "1") {
          el.removeAttribute("role");
          el.removeAttribute("data-a11y-region");
        }
        if (el.getAttribute("data-a11y-label") === "1") {
          el.removeAttribute("aria-label");
          el.removeAttribute("data-a11y-label");
        }
      }
    });
  }
  markScrollableRegions();
  window.addEventListener("load", markScrollableRegions);
  var resizeTimer = null;
  window.addEventListener("resize", function () {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(markScrollableRegions, 160);
  });

  /* ---------- lightbox ---------- */
  var lightbox = document.getElementById("lightbox");
  var lightboxImage = lightbox ? lightbox.querySelector(".lightbox-media img") : null;
  var lightboxTitle = lightbox ? lightbox.querySelector(".lightbox-caption strong") : null;
  var lightboxMeta = lightbox ? lightbox.querySelector(".lightbox-caption span") : null;
  var lightboxCount = lightbox ? lightbox.querySelector(".lightbox-count") : null;
  var lightboxList = [];
  var lightboxIndex = 0;
  var opener = null;

  function prepareLightbox() {
    lightboxList = visibleCards();
    if (lightboxIndex >= lightboxList.length) lightboxIndex = 0;
  }

  function showLightbox(index) {
    if (!lightbox || !lightboxList.length) return;
    lightboxIndex = (index + lightboxList.length) % lightboxList.length;
    var card = lightboxList[lightboxIndex];
    var sourceImage = card.querySelector("img");
    var title = card.querySelector(".art-title");
    var style = card.querySelector(".art-style");
    var meta = card.getAttribute("data-caption") || "";
    lightboxImage.src = sourceImage.currentSrc || sourceImage.src;
    lightboxImage.alt = sourceImage.alt;
    lightboxTitle.textContent = title ? title.textContent : "";
    lightboxMeta.textContent = meta || (style ? style.textContent : "");
    lightboxCount.textContent = (lightboxIndex + 1) + " / " + lightboxList.length;
    if (lightboxImage && lightboxList.length > 1) {
      var next = lightboxList[(lightboxIndex + 1) % lightboxList.length].querySelector("img");
      var preload = new Image();
      preload.src = next?.currentSrc || next?.src || "";
    }
  }

  if (lightbox && lightboxImage) {
    cards.forEach(function (card) {
      var link = card.querySelector(".art-link");
      if (!link) return;
      link.addEventListener("click", function (event) {
        event.preventDefault();
        opener = link;
        prepareLightbox();
        showLightbox(lightboxList.indexOf(card));
        if (typeof lightbox.showModal === "function") lightbox.showModal();
        else lightbox.setAttribute("open", "");
        document.body.classList.add("modal-open");
      });
    });

    lightbox.querySelector(".lightbox-close").addEventListener("click", function () {
      lightbox.close();
    });
    lightbox.querySelector(".lightbox-prev").addEventListener("click", function () {
      showLightbox(lightboxIndex - 1);
    });
    lightbox.querySelector(".lightbox-next").addEventListener("click", function () {
      showLightbox(lightboxIndex + 1);
    });
    lightbox.addEventListener("click", function (event) {
      if (event.target === lightbox) lightbox.close();
    });
    lightbox.addEventListener("keydown", function (event) {
      if (event.key === "ArrowLeft") {
        event.preventDefault();
        showLightbox(lightboxIndex - 1);
      } else if (event.key === "ArrowRight") {
        event.preventDefault();
        showLightbox(lightboxIndex + 1);
      }
    });
    lightbox.addEventListener("close", function () {
      document.body.classList.remove("modal-open");
      if (opener && typeof opener.focus === "function") opener.focus();
    });
  }

})();
