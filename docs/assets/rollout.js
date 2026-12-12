// The three evaluation GIFs share a frame schedule. Use one clock for all
// three so that each swap and the final reveal can be compared directly.
async function setUpRollouts() {
  const images = [...document.querySelectorAll(".rollouts img")];
  const controls = document.querySelector("#controls");
  const toggle = document.querySelector("#toggle");
  const replay = document.querySelector("#replay");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  await Promise.all(images.map(image => image.decode()));
  const frames = images.map(image => {
    const canvas = document.createElement("canvas");
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", image.alt);
    return canvas;
  });
  const contexts = frames.map(canvas => canvas.getContext("2d"));
  const showFrames = () => images.forEach((img, i) => img.replaceWith(frames[i]));
  const showGIFs = () => frames.forEach((canvas, i) => canvas.replaceWith(images[i]));

  // Browsers without WebCodecs can switch between the GIFs and their first frames.
  function nativePlayback() {
    images.forEach((img, i) => contexts[i].drawImage(img, 0, 0));
    if (reducedMotion) showFrames();
    else showGIFs();
    replay.hidden = true;
    toggle.textContent = reducedMotion ? "Play" : "Stop";
    toggle.onclick = () => {
      const stopped = frames[0].isConnected;
      if (stopped) showGIFs();
      else showFrames();
      toggle.textContent = stopped ? "Stop" : "Play";
    };
    controls.hidden = false;
  }

  if (!window.ImageDecoder || !await ImageDecoder.isTypeSupported("image/gif")) {
    nativePlayback();
    return;
  }

  const decoders = await Promise.all(images.map(async img => {
    const response = await fetch(img.src, {cache: "force-cache"});
    const decoder = new ImageDecoder({type: "image/gif", data: await response.arrayBuffer()});
    await decoder.tracks.ready;
    return decoder;
  }));
  const total = decoders[0].tracks.selectedTrack.frameCount;
  let index = 0;
  let timer;
  let generation = 0;
  let playing = !reducedMotion;

  async function draw() {
    const request = ++generation;
    clearTimeout(timer);
    const decoded = await Promise.all(decoders.map(d => d.decode({frameIndex: index})));
    try {
      if (request !== generation) return;
      decoded.forEach(({image}, i) => contexts[i].drawImage(image, 0, 0));
      index = (index + 1) % total;
      if (playing) timer = setTimeout(advance, decoded[0].image.duration / 1000);
    } finally {
      decoded.forEach(({image}) => image.close());
    }
  }

  function advance() {
    draw().catch(nativePlayback);
  }
  toggle.onclick = () => {
    playing = !playing;
    toggle.textContent = playing ? "Pause" : "Play";
    if (playing) advance();
    else clearTimeout(timer);
  };
  replay.onclick = () => {
    index = 0;
    playing = true;
    toggle.textContent = "Pause";
    advance();
  };
  await draw();
  showFrames();
  toggle.textContent = playing ? "Pause" : "Play";
  controls.hidden = false;
}

// The unmodified GIFs remain visible even if scripting or decoding is unavailable.
setUpRollouts().catch(() => {});
