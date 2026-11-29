const TIPS = {
  cardboard: "Kardus: pipihkan dan jaga tetap kering. Kardus yang basah atau berminyak sulit didaur ulang.",
  glass: "Kaca: bilas sebelum dibuang. Hati-hati dengan pecahan, bungkus dulu agar tidak melukai petugas.",
  metal: "Logam: bilas sisa makanan pada kaleng. Logam bisa dilebur dan didaur ulang berkali-kali.",
  paper: "Kertas: pisahkan dari sampah basah. Kertas yang berminyak atau basah sulit didaur ulang.",
  plastic: "Plastik: bilas dan keringkan. Lihat kode segitiga di dasar kemasan untuk jenis plastiknya.",
  trash: "Sampah lainnya: biasanya tidak bisa didaur ulang, buang ke tempat sampah residu."
};
const MIN_CONFIDENCE = 50; // di bawah nilai ini, tampilkan peringatan

const $ = (id) => document.getElementById(id);
const fileInput = $("file"), drop = $("drop"), preview = $("preview");
const runBtn = $("run"), errorBox = $("error");
let chosenFile = null;

async function readJson(res) {
  const text = await res.text();

  try {
    return JSON.parse(text);
  } catch {
    throw new Error(
      `Server mengirim respons bukan JSON (HTTP ${res.status}). ` +
      `Pastikan aplikasi dijalankan melalui Flask.`
    );
  }
}

function showError(text) {
  errorBox.textContent = text;
  errorBox.hidden = !text;
}

function setFile(file) {
  showError("");
  if (!file) return;
  if (!file.type.startsWith("image/")) return showError("File harus berupa gambar.");
  if (file.size > 8 * 1024 * 1024) return showError("Ukuran gambar maksimal 8 MB.");
  chosenFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  $("drop-text").hidden = true;
  runBtn.disabled = false;
  $("result").hidden = true;
  $("empty").hidden = false;
}

fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) =>
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));

// Daftar model yang tersedia di server
fetch("/api/info")
  .then(async (res) => {
    const info = await readJson(res);

    if (!res.ok) {
      throw new Error(info.error || "Gagal mengambil informasi model.");
    }

    return info;
  })
  .then((info) => {
    const box = $("models");

    if (!info.models || !info.models.length) {
      showError("Belum ada file model di folder models/. Lihat README.");
      return;
    }

    info.models.forEach((m) => {
      const label = document.createElement("label");

      label.innerHTML = `<input type="radio" name="model" value="${m.key}"> ${m.name} <small>(akurasi uji ${m.accuracy.toFixed(2).replace(".", ",")}%)</small>`;

      label.querySelector("input").checked = m.key === info.default;
      box.appendChild(label);
    });

    box.hidden = info.models.length < 2;
  })
  .catch((err) => showError(err.message));

function selectedModel() {
  const r = document.querySelector('input[name="model"]:checked');
  return r ? r.value : "mobilenet";
}

function fmt(n) { return n.toFixed(1).replace(".", ","); }

function showResult(d) {
  $("empty").hidden = true;
  $("result").hidden = false;
  $("label").textContent = d.label_id.toLowerCase();
  $("conf").textContent = fmt(d.confidence) + "%";
  $("by").textContent = "(" + d.model + ")";
  $("warn").hidden = d.confidence >= MIN_CONFIDENCE;
  $("tip").textContent = TIPS[d.label];

  const bars = $("bars");
  bars.innerHTML = "";
  d.probabilities.forEach((p) => {
    const row = document.createElement("div");
    row.className = "bar" + (p.label === d.label ? " top1" : "");
    row.innerHTML = `<span class="name">${p.label_id}</span>
      <div class="track"><div class="fill" style="--c:var(--k-${p.label})"></div></div>
      <span class="pct">${fmt(p.value)}%</span>`;
    bars.appendChild(row);
    requestAnimationFrame(() => { row.querySelector(".fill").style.width = p.value + "%"; });
  });
}

runBtn.addEventListener("click", async () => {
  if (!chosenFile) return;
  showError("");
  runBtn.disabled = true;
  runBtn.textContent = "Memproses...";
  const form = new FormData();
  form.append("image", chosenFile);
  form.append("model", selectedModel());
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await readJson(res);
    if (!res.ok) throw new Error(data.error || "Terjadi kesalahan.");
    showResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = "Klasifikasikan";
  }
});


/* ---------- Hero: contoh prediksi bergantian ---------- */
// Foto dan persentase berasal dari data uji TrashNet, diprediksi oleh model MobileNetV2 proyek ini.
const SHOWCASE = [
  { k: "plastic",   nama: "Plastik",        conf: 99.8 },
  { k: "glass",     nama: "Kaca",           conf: 99.9 },
  { k: "metal",     nama: "Logam",          conf: 99.8 },
  { k: "paper",     nama: "Kertas",         conf: 100.0 },
  { k: "cardboard", nama: "Kardus",         conf: 100.0 },
  { k: "trash",     nama: "Sampah lainnya", conf: 97.5 }
];

(function heroDemo() {
  const img = $("stage-img");
  if (!img) return;
  const base = img.getAttribute("src").replace(/[^/]+$/, "");
  SHOWCASE.forEach((s) => { const p = new Image(); p.src = base + s.k + ".jpg"; });
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  let i = 0;
  function show(n) {
    const s = SHOWCASE[n];
    img.classList.add("out");
    setTimeout(() => {
      img.src = base + s.k + ".jpg";
      img.alt = "Contoh foto " + s.nama.toLowerCase() + " dari dataset TrashNet";
      $("stage-label").textContent = s.nama;
      $("stage-conf").textContent = fmt(s.conf) + "% yakin";
      $("stage-dot").style.setProperty("--k", "var(--k-" + s.k + ")");
      img.classList.remove("out");
    }, 450);
  }
  $("stage-dot").style.setProperty("--k", "var(--k-plastic)");
  setInterval(() => { i = (i + 1) % SHOWCASE.length; show(i); }, 3800);
})();

/* ---------- Fitur Kamera ---------- */

let cameraStream = null;

const openCameraBtn = $("openCamera");
const closeCameraBtn = $("closeCamera");
const capturePhotoBtn = $("capturePhoto");
const cameraContainer = $("cameraContainer");
const cameraPreview = $("cameraPreview");
const cameraCanvas = $("cameraCanvas");

if (openCameraBtn) {
  openCameraBtn.addEventListener("click", async () => {
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false
      });

      cameraPreview.srcObject = cameraStream;
      cameraContainer.hidden = false;
      await cameraPreview.play();

    } catch (err) {
      showError("Kamera tidak dapat dibuka. Pastikan izin kamera sudah diberikan.");
    }
  });
}

if (closeCameraBtn) {
  closeCameraBtn.addEventListener("click", stopCamera);
}

if (capturePhotoBtn) {
  capturePhotoBtn.addEventListener("click", () => {
    if (!cameraStream) return;

    cameraCanvas.width = cameraPreview.videoWidth;
    cameraCanvas.height = cameraPreview.videoHeight;

    const context = cameraCanvas.getContext("2d");
    context.drawImage(
      cameraPreview,
      0,
      0,
      cameraCanvas.width,
      cameraCanvas.height
    );

    cameraCanvas.toBlob((blob) => {
      if (!blob) {
        showError("Gagal mengambil foto dari kamera.");
        return;
      }

      const photo = new File(
        [blob],
        "foto-kamera.jpg",
        { type: "image/jpeg" }
      );

      // Menggunakan fungsi setFile yang sudah ada
      setFile(photo);

      // Supaya input file juga berisi foto kamera
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(photo);
      fileInput.files = dataTransfer.files;

      stopCamera();
    }, "image/jpeg", 0.92);
  });
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  if (cameraPreview) {
    cameraPreview.srcObject = null;
  }

  if (cameraContainer) {
    cameraContainer.hidden = true;
  }
}

