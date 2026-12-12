// Keep the original animated GIF as the fallback, including without JavaScript.
async function addPlaybackControls() {
  const image = document.querySelector("#rollout");
  const controls = document.querySelector("#controls");
  const toggle = document.querySelector("#toggle");
  const replay = document.querySelector("#replay");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)");
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", image.alt);
  const context = canvas.getContext("2d");

  if (!window.ImageDecoder || !await ImageDecoder.isTypeSupported("image/gif")) {
    // Native GIF playback has no seek API. Offer the first frame as a still.
    context.drawImage(image, 0, 0);
    if (reduce.matches) image.replaceWith(canvas);
    controls.hidden = false;
    replay.hidden = true;
    toggle.textContent = reduce.matches ? "Play" : "Stop";
    toggle.onclick = () => {
      const paused = canvas.isConnected;
      if (paused) canvas.replaceWith(image);
      else image.replaceWith(canvas);
      toggle.textContent = paused ? "Stop" : "Play";
    };
    return;
  }

  // Use the GIF's own frame durations, including the hold on the final reveal.
  const response = await fetch(image.src, {cache: "force-cache"});
  const decoder = new ImageDecoder({type: "image/gif", data: await response.arrayBuffer()});
  await decoder.tracks.ready;
  const total = decoder.tracks.selectedTrack.frameCount;
  let playing = !reduce.matches;
  let index = 0;
  let timer;
  let generation = 0;

  async function draw() {
    const request = ++generation;
    clearTimeout(timer);
    const {image: frame} = await decoder.decode({frameIndex: index});
    if (request !== generation) {
      frame.close();
      return;
    }
    context.drawImage(frame, 0, 0);
    const delay = frame.duration / 1000;
    frame.close();
    index = (index + 1) % total;
    if (playing) timer = setTimeout(draw, delay);
  }

  function play() {
    playing = true;
    toggle.textContent = "Pause";
    draw();
  }
  toggle.onclick = () => {
    if (!playing) return play();
    playing = false;
    clearTimeout(timer);
    toggle.textContent = "Play";
  };
  replay.onclick = () => {
    index = 0;
    play();
  };
  await draw();
  image.replaceWith(canvas);
  controls.hidden = false;
  toggle.textContent = playing ? "Pause" : "Play";
}

addPlaybackControls().catch(() => {
  // The browser can still display the plain GIF if the decoder is unavailable.
});
