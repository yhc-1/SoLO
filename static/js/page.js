// Clips play (muted) while they are on screen and pause when they leave; a carousel switches between its clips with the arrows, the arrow keys or a swipe.
(function () {
  var still = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var videos = Array.prototype.slice.call(document.querySelectorAll("video"));

  function shown(v) { return v.offsetParent !== null; }
  function play(v) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }

  if (!still && "IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        var v = e.target;
        if (e.isIntersecting && e.intersectionRatio >= 0.6 && shown(v)) { if (!v.dataset.stopped) play(v); }
        else v.pause();
      });
    }, { threshold: [0, 0.6] });
    videos.forEach(function (v) {
      // a pause by the reader is respected until they press play again
      v.addEventListener("pause", function () { if (v.dataset.byUser) v.dataset.stopped = "1"; });
      v.addEventListener("play", function () { delete v.dataset.stopped; });
      v.addEventListener("pointerdown", function () { v.dataset.byUser = "1"; setTimeout(function () { delete v.dataset.byUser; }, 400); });
      io.observe(v);
    });
  }

  Array.prototype.forEach.call(document.querySelectorAll("[data-carousel]"), function (c) {
    var slides = Array.prototype.slice.call(c.querySelectorAll(".slide"));
    var title = c.querySelector(".ctitle"), at = 0;
    function go(n) {
      slides[at].classList.remove("is-on");
      slides[at].querySelector("video").pause();
      at = (n + slides.length) % slides.length;
      slides[at].classList.add("is-on");
      title.textContent = (at + 1) + " / " + slides.length + "  ·  " + slides[at].dataset.title;
      if (!still) play(slides[at].querySelector("video"));
    }
    // a clip that reaches its end hands over to the next one; after the last comes the first
    slides.forEach(function (s) {
      var v = s.querySelector("video");
      v.loop = false;
      v.addEventListener("ended", function () { if (s === slides[at]) go(at + 1); });
    });
    c.querySelector("[data-prev]").addEventListener("click", function () { go(at - 1); });
    c.querySelector("[data-next]").addEventListener("click", function () { go(at + 1); });
    // a horizontal swipe on a touch screen switches the slide
    var x0 = null, y0 = null;
    c.addEventListener("touchstart", function (e) { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
    c.addEventListener("touchend", function (e) {
      if (x0 === null) return;
      var dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
      x0 = null;
      if (Math.abs(dx) > 45 && Math.abs(dx) > 1.5 * Math.abs(dy)) go(at + (dx < 0 ? 1 : -1));
    }, { passive: true });
    c.addEventListener("keydown", function (e) {
      if (e.key === "ArrowLeft") go(at - 1);
      if (e.key === "ArrowRight") go(at + 1);
    });
    title.textContent = "1 / " + slides.length + "  ·  " + slides[0].dataset.title;
  });

  // highlight the section in view in the top bar
  var links = Array.prototype.slice.call(document.querySelectorAll(".story a"));
  if ("IntersectionObserver" in window) {
    var so = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        links.forEach(function (a) { a.classList.toggle("is-here", a.getAttribute("href") === "#" + e.target.id); });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    links.forEach(function (a) { var t = document.querySelector(a.getAttribute("href")); if (t) so.observe(t); });
  }
})();
