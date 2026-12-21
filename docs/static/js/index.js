// Each viewer shows one video, selected by its dataset buttons and, if present, its slider.
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

if (still) {
  document.querySelectorAll("video[autoplay]").forEach((video) => {
    video.autoplay = false;
    video.pause();
    video.controls = true;
  });
}

document.querySelectorAll(".viewer").forEach((viewer) => {
  const stage = viewer.querySelector(".stage");
  const buttons = [...viewer.querySelectorAll("[data-dataset]")];
  const slider = viewer.querySelector("input[type=range]");
  const ratios = (viewer.dataset.ratios || "").split(",");
  const videos = new Map();
  let dataset = buttons[0].dataset.dataset;
  let shown = null;
  let wanted = null;

  const path = (ratio) => viewer.dataset.pattern.replace("{dataset}", dataset).replace("{ratio}", ratio);

  function load(src) {
    if (!videos.has(src)) {
      const video = document.createElement("video");
      Object.assign(video, { src, muted: true, loop: true, playsInline: true, preload: "auto", controls: still });
      stage.append(video);
      videos.set(src, video);
    }
    return videos.get(src);
  }

  function show(video) {
    if (video !== wanted || video === shown) return;
    if (shown) {
      video.currentTime = shown.currentTime; // continue from the same angle
      shown.pause();
      shown.classList.remove("is-shown");
    }
    video.classList.add("is-shown");
    if (!still) video.play().catch(() => (video.controls = true));
    shown = video;
  }

  function update() {
    const ratio = slider ? ratios[slider.value] : "";
    const name = buttons.find((b) => b.dataset.dataset === dataset).textContent;
    if (slider) {
      viewer.querySelector("output").textContent = `${ratio} %`;
      slider.setAttribute("aria-valuetext", `${ratio} %`);
    }
    wanted = load(path(ratio));
    wanted.setAttribute("aria-label", `Rotating 3D renderings, ${name}${ratio && `, ${ratio} % of the pixels`}`);
    const video = wanted;
    if (video.readyState >= 2) show(video);
    else video.addEventListener("loadeddata", () => show(video), { once: true });
    ratios.forEach((r) => load(path(r))); // the other positions of the slider
  }

  buttons.forEach((button) =>
    button.addEventListener("click", () => {
      dataset = button.dataset.dataset;
      buttons.forEach((b) => b.setAttribute("aria-pressed", b === button));
      update();
    }));
  if (slider) slider.addEventListener("input", update);

  // load the videos only when the viewer comes near the screen
  new IntersectionObserver((entries, observer) => {
    if (entries.some((e) => e.isIntersecting)) {
      observer.disconnect();
      update();
    }
  }, { rootMargin: "300px" }).observe(viewer);
});
