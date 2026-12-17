
const $ = (s) => document.querySelector(s);

let currentBlob = null;
let stream = null;
let previewUrl = null;

const plantInfo = window.TOGA_INFO || {};

// ======================================
// 1. DETEKSI HP ATAU LAPTOP
// ======================================

function detectDevice() {
  const ua = navigator.userAgent || "";

  const isPhone =
    navigator.userAgentData?.mobile === true ||
    /Android|iPhone|iPod|iPad/i.test(ua);

  document.body.classList.toggle("is-phone", isPhone);

  console.log(
    isPhone ? "Perangkat HP terdeteksi" : "Perangkat laptop terdeteksi"
  );
}

detectDevice();

// ======================================
// 2. FUNGSI BANTU
// ======================================

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;"
  }[c]));

const pct = (x) => `${(Number(x || 0) * 100).toFixed(1)}%`;

function normalizeName(name) {
  return String(name || "")
    .replaceAll("_", " ")
    .trim()
    .toLowerCase();
}

function getPlantInfo(name) {
  const key = Object.keys(plantInfo).find(
    (k) => normalizeName(k) === normalizeName(name)
  );

  return key ? plantInfo[key] : {};
}

// ======================================
// 3. TAB UPLOAD DAN KAMERA
// ======================================

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
    });

    $("#tab-upload").hidden = btn.dataset.tab !== "upload";
    $("#tab-camera").hidden = btn.dataset.tab !== "camera";

    if (btn.dataset.tab !== "camera") {
      stopCamera();
    }
  });
});

// ======================================
// 4. INFORMASI TANAMAN
// ======================================

document.querySelectorAll(".species-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    const name = btn.dataset.plant;
    const info = getPlantInfo(name);

    $("#speciesName").textContent = name;
    $("#speciesLatin").textContent = info.nama_latin || "";

    $("#speciesPart").textContent = info.bagian
      ? "Bagian yang digunakan: " + info.bagian
      : "";

    $("#speciesBenefits").innerHTML =
      (info.khasiat || [])
        .map((item) => `<li>${esc(item)}</li>`)
        .join("");

    $("#speciesUsage").innerHTML =
      (info.cara_penggunaan || [])
        .map((item) => `<li>${esc(item)}</li>`)
        .join("");

    $("#speciesWarning").textContent = info.peringatan
      ? "⚠️ Perhatian: " + info.peringatan
      : "";

    $("#speciesDetail").hidden = false;

    document.querySelectorAll(".species-pill").forEach((b) => {
      b.classList.toggle("selected", b === btn);
    });

    $("#speciesDetail").scrollIntoView({
      behavior: "smooth",
      block: "nearest"
    });
  });
});

$("#closeSpecies").addEventListener("click", () => {
  $("#speciesDetail").hidden = true;

  document.querySelectorAll(".species-pill").forEach((b) => {
    b.classList.remove("selected");
  });
});

// ======================================
// 5. MEMPERKECIL FOTO
// ======================================

async function downscale(blob, max = 1024) {
  const bmp = await createImageBitmap(blob);

  const scale = Math.min(
    1,
    max / Math.max(bmp.width, bmp.height)
  );

  const canvas = $("#canvas");

  canvas.width = Math.round(bmp.width * scale);
  canvas.height = Math.round(bmp.height * scale);

  canvas.getContext("2d").drawImage(
    bmp,
    0,
    0,
    canvas.width,
    canvas.height
  );

  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (result) => {
        if (result) resolve(result);
        else reject(new Error("Gagal memproses foto."));
      },
      "image/jpeg",
      0.92
    );
  });
}

// ======================================
// 6. MENAMPILKAN PREVIEW FOTO
// ======================================

async function setImage(blob) {
  if (!blob || !blob.type.startsWith("image/")) {
    alert("Pilih file gambar yang valid.");
    return;
  }

  try {
    currentBlob = await downscale(blob);
  } catch (err) {
    console.warn("Foto digunakan tanpa diperkecil:", err);
    currentBlob = blob;
  }

  stopCamera();

  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }

  previewUrl = URL.createObjectURL(currentBlob);

  $("#preview").src = previewUrl;
  $("#previewBox").hidden = false;
  $("#result").hidden = true;

  $("#previewBox").scrollIntoView({
    behavior: "smooth",
    block: "nearest"
  });
}

// ======================================
// 7. UPLOAD FOTO DARI GALERI
// ======================================

$("#fileInput").addEventListener("change", (e) => {
  const file = e.target.files[0];

  if (file) setImage(file);

  e.target.value = "";
});

// ======================================
// 8. AMBIL FOTO DARI KAMERA HP
// ======================================

$("#captureInput").addEventListener("change", (e) => {
  const file = e.target.files[0];

  if (file) {
    setImage(file);
  }

  e.target.value = "";
});

// ======================================
// 9. DRAG AND DROP
// ======================================

const dz = $("#dropzone");

["dragenter", "dragover"].forEach((eventName) => {
  dz.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.add("drag");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dz.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dz.classList.remove("drag");
  });
});

dz.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];

  if (file && file.type.startsWith("image/")) {
    setImage(file);
  } else {
    alert("Silakan masukkan file gambar JPG, PNG, atau WEBP.");
  }
});

// ======================================
// 10. KAMERA WEBCAM LAPTOP
// ======================================

async function startCamera() {
  if (document.body.classList.contains("is-phone")) {
    return;
  }

  if (!navigator.mediaDevices?.getUserMedia) {
    $("#camMsg").textContent =
      "Kamera membutuhkan HTTPS atau localhost. Periksa alamat akses web.";
    return;
  }

  try {
    stopCamera();

    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "user"
      },
      audio: false
    });

    $("#video").srcObject = stream;

    await $("#video").play();

    $("#snap").disabled = false;
    $("#camMsg").textContent = "Kamera siap digunakan.";

  } catch (err) {
    $("#camMsg").textContent =
      "Kamera tidak dapat diakses. Periksa izin kamera browser.";

    console.error("Kesalahan kamera:", err);
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
  }

  stream = null;

  const video = $("#video");

  if (video) {
    video.srcObject = null;
  }

  const snap = $("#snap");

  if (snap) {
    snap.disabled = true;
  }
}

$("#startCam").addEventListener("click", startCamera);

// ======================================
// 11. JEPRET FOTO DARI WEBCAM LAPTOP
// ======================================

$("#snap").addEventListener("click", () => {
  const video = $("#video");

  if (!video.videoWidth || !video.videoHeight) {
    $("#camMsg").textContent = "Kamera belum siap.";
    return;
  }

  const canvas = $("#canvas");

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  canvas.getContext("2d").drawImage(
    video,
    0,
    0,
    canvas.width,
    canvas.height
  );

  canvas.toBlob((blob) => {
    if (blob) {
      setImage(blob);
    }
  }, "image/jpeg", 0.92);
});

// ======================================
// 12. KIRIM FOTO KE MODEL AI
// ======================================

$("#analyze").addEventListener("click", async () => {
  if (!currentBlob) {
    alert("Silakan pilih atau ambil foto terlebih dahulu.");
    return;
  }

  const box = $("#result");

  box.hidden = false;
  box.innerHTML = '<div class="spinner">Menganalisis foto...</div>';

  const formData = new FormData();

  formData.append("image", currentBlob, "foto.jpg");

  $("#analyze").disabled = true;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Terjadi kesalahan.");
    }

    render(data);

  } catch (err) {
    box.innerHTML = `
      <div class="reject">
        ⚠️ ${esc(err.message)}
      </div>
    `;

  } finally {
    $("#analyze").disabled = false;

    box.scrollIntoView({
      behavior: "smooth",
      block: "start"
    });
  }
});

// ======================================
// 13. MENAMPILKAN HASIL IDENTIFIKASI
// ======================================

function render(d) {
  const box = $("#result");

  const confidence = Number(d.confidence || 0);
  const similarity = Number(d.similarity || 0);

  const thresholds = d.thresholds || {
    confidence: 0,
    similarity: 0
  };

  const tech = `
    <details>
      <summary>Detail teknis</summary>

      <p>
        Kelas tertinggi: ${esc(d.predicted)}
        · Confidence: ${pct(confidence)}
        (ambang ${pct(thresholds.confidence)})
        · Similarity: ${similarity.toFixed(3)}
        (ambang ${Number(thresholds.similarity || 0).toFixed(3)})
      </p>

      <ul>
        ${(d.top3 || []).map((item) => `
          <li>
            ${esc(item.name)}: ${pct(item.prob)}
          </li>
        `).join("")}
      </ul>
    </details>
  `;

  // HASIL DITOLAK BACKEND
  if (!d.accepted) {
    box.innerHTML = `
      <div class="result">

        <span class="badge no">
          BUKAN TOGA
        </span>

        <h2>
          Objek tidak dikenali sebagai salah satu dari 5 jenis TOGA
        </h2>

        <div class="reject">
          ${(d.reasons || []).map((reason) => `
            <div>• ${esc(reason)}</div>
          `).join("")}
        </div>

        <p class="hint">
          Coba foto ulang satu helai daun dengan pencahayaan cukup
          dan latar belakang yang jelas.
        </p>

        ${tech}

      </div>
    `;

    return;
  }

  // HASIL DITERIMA BACKEND
  const info = d.info || {};

  const list = (items, tag = "ul") => `
    <${tag}>
      ${(items || []).map((item) => `
        <li>${esc(item)}</li>
      `).join("")}
    </${tag}>
  `;

  box.innerHTML = `
    <div class="result">

      <span class="badge ok">
        TERMASUK TOGA
      </span>

      <h2>${esc(d.predicted)}</h2>

      <p class="latin">
        ${esc(info.nama_latin || "")}
        ${info.bagian
          ? " · bagian dipakai: " + esc(info.bagian)
          : ""}
      </p>

      <div>
        Tingkat keyakinan:
        <b>${pct(confidence)}</b>
      </div>

      <div class="bar">
        <div style="width:${Math.max(0, Math.min(100, confidence * 100))}%"></div>
      </div>

      <h3>Khasiat</h3>
      ${list(info.khasiat)}

      <h3>Cara penggunaan</h3>
      ${list(info.cara_penggunaan, "ol")}

      ${info.peringatan ? `
        <div class="warn">
          ⚠️ <b>Perhatian:</b>
          ${esc(info.peringatan)}
        </div>
      ` : ""}

      ${tech}

    </div>
  `;
}
