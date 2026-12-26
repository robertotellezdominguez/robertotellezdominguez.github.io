/* Words that darken as the paragraph scrolls through the screen.
   This is the one effect from the Framer site that needs script. Without
   JavaScript the paragraph simply shows in full black, so nothing is lost.
   Anyone who has asked their system for less motion also gets it in one go. */
(function () {
  "use strict";

  var quiet = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function split(el) {
    var words = el.textContent.trim().split(/\s+/);
    el.textContent = "";
    var made = [];
    words.forEach(function (word, i) {
      var w = document.createElement("w");
      w.textContent = word;
      el.appendChild(w);
      if (i < words.length - 1) el.appendChild(document.createTextNode(" "));
      made.push(w);
    });
    return made;
  }

  function start() {
    var blocks = [].slice.call(document.querySelectorAll(".fade-words"));
    if (!blocks.length) return;

    if (quiet) {
      blocks.forEach(function (b) { b.classList.add("plain"); });
      return;
    }

    var items = blocks.map(function (el) { return { el: el, words: split(el) }; });

    var waiting = false;
    function draw() {
      waiting = false;
      var h = window.innerHeight;
      items.forEach(function (it) {
        var box = it.el.getBoundingClientRect();
        // nothing lit until the top of the text has risen past 80% of the
        // screen; everything lit by the time its bottom passes 45%.
        var from = h * 0.80, to = h * 0.45;
        var span = (box.height + (from - to)) || 1;
        var p = (from - box.top) / span;
        if (p < 0) p = 0; else if (p > 1) p = 1;
        var lit = Math.round(p * it.words.length);
        it.words.forEach(function (w, i) {
          var on = i < lit;
          if (w.classList.contains("on") !== on) w.classList.toggle("on", on);
        });
      });
    }
    function queue() { if (!waiting) { waiting = true; requestAnimationFrame(draw); } }

    window.addEventListener("scroll", queue, { passive: true });
    window.addEventListener("resize", queue);
    draw();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
