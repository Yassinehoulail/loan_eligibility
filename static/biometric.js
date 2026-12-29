(function () {
  const video = document.getElementById("webcam");
  const placeholder = document.getElementById("camera-placeholder");
  const startButton = document.getElementById("start-camera");
  const captureButton = document.getElementById("capture-face");
  const form = document.getElementById("verification-form");
  const captureInput = document.getElementById("capture-data-url");
  const sequenceInput = document.getElementById("capture-sequence-json");
  if (!video || !startButton || !captureButton || !form || !captureInput || !sequenceInput) return;

  const FRAME_COUNT = 8;
  const FRAME_INTERVAL_MS = 220;
  const MAX_FRAME_WIDTH = 640;
  const MAX_FRAME_HEIGHT = 480;
  let stream = null;

  function wait(milliseconds) {
    return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
  }

  function drawFrame(canvas, context) {
    const scale = Math.min(
      1,
      MAX_FRAME_WIDTH / video.videoWidth,
      MAX_FRAME_HEIGHT / video.videoHeight,
    );
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.65);
  }

  startButton.addEventListener("click", async function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      startButton.textContent = "Camera unavailable";
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
      video.hidden = false;
      placeholder.hidden = true;
      captureButton.disabled = false;
      startButton.textContent = "Camera active";
      startButton.disabled = true;
    } catch (_error) {
      startButton.textContent = "Camera access denied";
    }
  });

  captureButton.addEventListener("click", async function () {
    if (!video.videoWidth || !video.videoHeight) return;
    captureButton.disabled = true;
    captureButton.textContent = "Collecting liveness frames...";
    const canvas = document.createElement("canvas");
    const context = canvas.getContext("2d");
    const frames = [];
    for (let index = 0; index < FRAME_COUNT; index += 1) {
      frames.push(drawFrame(canvas, context));
      if (index < FRAME_COUNT - 1) await wait(FRAME_INTERVAL_MS);
    }
    captureInput.value = frames[frames.length - 1];
    sequenceInput.value = JSON.stringify(frames);
    captureButton.textContent = "Verifying...";
    if (stream) stream.getTracks().forEach((track) => track.stop());
    form.hidden = false;
    form.submit();
  });

  window.addEventListener("beforeunload", function () {
    if (stream) stream.getTracks().forEach((track) => track.stop());
  });
})();
