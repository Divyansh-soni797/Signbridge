// ROI Box
const roiBox = document.querySelector(".roi-box");
const cameraFeed = document.getElementById("cameraFeed");

let roi = { x: 100, y: 70, w: 200, h: 200 };
let isDragging = false, isResizing = false;
const resizeHandle = 15;

// Drag & resize ROI
roiBox.addEventListener('mousedown', e => {
  const rect = roiBox.getBoundingClientRect();
  if (e.offsetX > rect.width - resizeHandle && e.offsetY > rect.height - resizeHandle) {
    isResizing = true;
  } else {
    isDragging = true;
  }
});
document.addEventListener('mouseup', () => { isDragging = false; isResizing = false; });
document.addEventListener('mousemove', e => {
  const parentRect = cameraFeed.getBoundingClientRect();
  if (isDragging) {
    roi.x = e.clientX - parentRect.left - roi.w / 2;
    roi.y = e.clientY - parentRect.top - roi.h / 2;
  }
  if (isResizing) {
    roi.w = e.clientX - parentRect.left - roi.x;
    roi.h = e.clientY - parentRect.top - roi.y;
    roi.w = Math.max(30, roi.w);
    roi.h = Math.max(30, roi.h);
  }
  roi.x = Math.max(0, Math.min(parentRect.width - roi.w, roi.x));
  roi.y = Math.max(0, Math.min(parentRect.height - roi.h, roi.y));
  roiBox.style.left = roi.x + "px";
  roiBox.style.top = roi.y + "px";
  roiBox.style.width = roi.w + "px";
  roiBox.style.height = roi.h + "px";
  updateROI();
});

// Send ROI to backend
function updateROI() {
  fetch('/update_roi', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(roi)
  });
}

// Gesture Prediction
let gestureInterval;
function startPrediction() {
  gestureInterval = setInterval(() => {
    fetch('/predict')
      .then(response => response.json())
      .then(data => {
        document.getElementById('gestureText').innerText =
          `${data.gesture} ${data.emoji} (${data.confidence})`;
      })
      .catch(err => console.error("Prediction error:", err));
  }, 500); // every 0.5 sec
}

function stopPrediction() {
  clearInterval(gestureInterval);
}

// Reset
function resetData() {
  stopPrediction();
  roi = { x: 100, y: 70, w: 200, h: 200 };
  roiBox.style.left = roi.x + "px";
  roiBox.style.top = roi.y + "px";
  roiBox.style.width = roi.w + "px";
  roiBox.style.height = roi.h + "px";
  updateROI();
  document.getElementById('gestureText').innerText = "✋ Waiting...";
}

// Voice
let utterance;
function playVoice() {
  let text = document.getElementById('gestureText').innerText;
  if (text && text !== "✋ Waiting...") {
    utterance = new SpeechSynthesisUtterance(text);
    speechSynthesis.speak(utterance);
  }
}

function pauseVoice() {
  speechSynthesis.cancel();
}
