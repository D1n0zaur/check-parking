/*
  Подсчёт парковочных мест — клиентская часть.
  Vanilla JS, без фреймворков.
  API-запросы отправляются на относительный путь /detect.
*/

(function () {
  "use strict";

  // --- DOM элементы ---
  const el = {
    fileInput: document.getElementById("file-input"),
    fileBtn: document.getElementById("file-btn"),
    fileError: document.getElementById("file-error"),
    confSlider: document.getElementById("conf-slider"),
    confValue: document.getElementById("conf-value"),
    spacesInput: document.getElementById("spaces-input"),
    analyzeBtn: document.getElementById("analyze-btn"),
    statsBlock: document.getElementById("stats-block"),
    statTotal: document.getElementById("stat-total"),
    statOccupied: document.getElementById("stat-occupied"),
    statFree: document.getElementById("stat-free"),
    statRate: document.getElementById("stat-rate"),
    canvasEmpty: document.getElementById("canvas-empty"),
    canvasWrap: document.getElementById("canvas-wrap"),
    imageMeta: document.getElementById("image-meta"),
    resultImage: document.getElementById("result-image"),
    loading: document.getElementById("loading"),
    errorMessage: document.getElementById("error-message"),
    noDetections: document.getElementById("no-detections"),
    detectionsTbody: document.getElementById("detections-tbody"),
  };

  // --- Состояние ---
  let selectedFile = null;

  // --- Обработчики событий ---

  el.fileBtn.addEventListener("click", () => {
    el.fileInput.click();
  });

  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;

    if (!file.type.match(/image\/(jpeg|png)/)) {
      el.fileError.textContent = "Поддерживаются только форматы JPG и PNG.";
      selectedFile = null;
      el.analyzeBtn.disabled = true;
      return;
    }

    el.fileError.textContent = "";
    selectedFile = file;
    el.analyzeBtn.disabled = false;

    resetResults();
  });

  el.confSlider.addEventListener("input", (e) => {
    el.confValue.textContent = parseFloat(e.target.value).toFixed(2);
  });

  el.analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    await sendRequest();
  });

  // --- Функции ---

  function resetResults() {
    el.canvasEmpty.style.display = "";
    el.canvasWrap.style.display = "none";
    el.loading.style.display = "none";
    el.errorMessage.style.display = "none";
    el.noDetections.style.display = "none";
    el.statsBlock.style.display = "none";
    el.detectionsTbody.innerHTML = '<tr class="empty-row"><td colspan="6">Нет данных</td></tr>';
  }

  async function sendRequest() {
    if (!selectedFile) return;

    el.canvasEmpty.style.display = "none";
    el.canvasWrap.style.display = "none";
    el.errorMessage.style.display = "none";
    el.noDetections.style.display = "none";
    el.loading.style.display = "";
    el.analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("conf", el.confSlider.value);
    formData.append("total_spaces", el.spacesInput.value);

    try {
      const response = await fetch("/detect", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: "Неизвестная ошибка" }));
        throw new Error(errorData.detail || `Ошибка ${response.status}`);
      }

      const data = await response.json();
      displayResults(data);
    } catch (error) {
      showError(error.message);
    } finally {
      el.loading.style.display = "none";
      el.analyzeBtn.disabled = false;
    }
  }

  function displayResults(data) {
    el.resultImage.src = data.image_base64;
    el.canvasWrap.style.display = "";
    el.imageMeta.textContent = `Всего мест: ${data.total_spaces}`;

    el.statTotal.textContent = data.total_spaces;
    el.statOccupied.textContent = data.occupied;
    el.statFree.textContent = data.free;
    el.statRate.textContent = `${data.occupancy_rate}%`;
    el.statsBlock.style.display = "";

    renderTable(data.detections);

    if (data.occupied === 0) {
      el.noDetections.style.display = "";
    }
  }

  function renderTable(detections) {
    if (detections.length === 0) {
      el.detectionsTbody.innerHTML = '<tr class="empty-row"><td colspan="6">Нет детекций</td></tr>';
      return;
    }

    el.detectionsTbody.innerHTML = detections
      .map(
        (det) => `
      <tr>
        <td>${det.id}</td>
        <td>${det.confidence.toFixed(2)}</td>
        <td>${det.x_center.toFixed(3)}</td>
        <td>${det.y_center.toFixed(3)}</td>
        <td>${det.width_px}</td>
        <td>${det.height_px}</td>
      </tr>
    `
      )
      .join("");
  }

  function showError(message) {
    el.errorMessage.textContent = `Ошибка: ${message}`;
    el.errorMessage.style.display = "";
  }
})();