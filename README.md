# AI Upscaler Foto (untuk Adobe Stock)

Aplikasi web statis satu halaman untuk meng-upscale foto hasil AI sebelum diunggah ke Adobe Stock Contributor.
Berjalan **100% di browser**: tanpa backend, tanpa login, tanpa API key, tanpa watermark, tanpa batas pemakaian.
**Foto tidak pernah meninggalkan perangkat Anda** — tidak ada upload ke server mana pun.

- Model: **RealESRGAN_x4plus** (model foto/umum dari [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), *bukan* model anime)
- Runtime: [ONNX Runtime Web](https://onnxruntime.ai/) 1.31.1 dari CDN — WebGPU → WebGL → WASM (CPU)
- Output: JPEG kualitas 95, sRGB, tanpa metadata, nama `namaasli_upscaled.jpg`

## Fitur

- Seret & lepas atau pilih banyak file sekaligus; antrean diproses satu per satu dengan status per file
  (*Antre* / *Memproses x%* / *Selesai* / *Gagal* / *Dibatalkan*).
- Mode **2×**, **4×**, dan **Target 16 MP**: 4000×4000 untuk foto persegi, 4899×3266 untuk 3:2 landscape
  (3266×4899 untuk 2:3 portrait). Rasio lain tetap dijaga: dipilih ukuran terkecil dengan total ≥ 16.000.000 piksel.
- Inferensi ber-tile (default 192 px di GPU desktop, 128 px di HP/CPU) dengan overlap 12 px dan *feather blending*
  linear di area overlap → tidak ada garis sambungan, dan browser tidak kehabisan memori.
- **Warna asli dipertahankan**: luminance (detail) diambil dari hasil AI, kroma (Cb/Cr) dari upscale bikubik foto asli.
  Bisa dimatikan lewat centang *Pertahankan warna asli*.
- **Fallback otomatis**: jika model gagal dimuat atau inferensi gagal, foto tetap diproses dengan upscale kanvas
  berkualitas tinggi (bikubik + unsharp mask pada luma) dan diberi label jelas **fallback (non-AI)**.
- Progress bar, waktu berjalan, perkiraan sisa waktu, status per tile, tombol **Batalkan**.
- Tombol **Unduh** per hasil (`<a download>`) dan **Unduh semua (.zip)** (JSZip, tanpa kompresi ulang).
- Model (±67 MB) diunduh sekali lalu disimpan di Cache Storage browser.
- UI bahasa Indonesia, ramah HP (iPhone Safari), semua kontrol bisa dipakai dengan keyboard.

## Cara pakai

1. Buka halaman aplikasinya.
2. Seret foto ke kotak unggah, atau klik/tekan Enter untuk memilih file.
3. Pilih mode (2×, 4×, Target 16 MP). Kualitas JPEG default 95.
4. Klik **Mulai Upscale**. Pertama kali, model AI diunduh (±67 MB) — berikutnya diambil dari cache.
5. Setelah status *Selesai*, klik **Unduh** atau **Unduh semua (.zip)**.

Tips: pakai Chrome/Edge terbaru (desktop) atau Safari terbaru (macOS/iOS 26) agar WebGPU aktif. Biarkan tab tetap
terbuka selama proses — di iPhone, jangan pindah aplikasi sampai selesai.

## Deploy ke GitHub Pages

1. Buat repo baru (public) di GitHub, mis. `ai-upscaler`.
2. Push isi folder ini ke branch `main` (pakai `git` atau GitHub Desktop):
   ```bash
   git init && git add . && git commit -m "AI upscaler"
   git branch -M main
   git remote add origin https://github.com/<username>/ai-upscaler.git
   git push -u origin main
   ```
   Catatan: file model 67 MB **tidak bisa** diunggah lewat tombol "Upload files" di web GitHub (batas 25 MB),
   jadi pakai `git`/GitHub Desktop. GitHub akan menampilkan peringatan ukuran > 50 MB — itu normal, batas kerasnya 100 MB.
   **Jangan** memakai Git LFS untuk file model: GitHub Pages tidak menyajikan file LFS.
3. Di repo: **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch: `main` / `(root)` → Save**.
4. Tunggu 1–2 menit, situs aktif di `https://<username>.github.io/ai-upscaler/`.

Tidak ada build step. File `.nojekyll` memastikan semua file disajikan apa adanya.

## Parameter URL (untuk otomasi)

| Parameter | Nilai | Keterangan |
|---|---|---|
| `scale` | `2`, `4` | Mode skala |
| `mode` | `16mp` | Target 16 MP (mengalahkan `scale`) |
| `quality` | `50`–`100` | Kualitas JPEG (default 95) |
| `color` | `0` / `1` | Pertahankan warna asli (default 1) |
| `autostart` | `1` | Langsung mulai setelah file dipilih |
| `backend` | `webgpu`, `webgl`, `wasm`, `fallback` | Paksa backend (default otomatis) |
| `tile` | `64`–`512` | Ukuran tile input (px) |
| `maxai` | angka (MP) | Batas ukuran input untuk AI (default 4.2 MP desktop / 2.2 MP HP) |

Contoh: `https://<username>.github.io/ai-upscaler/?scale=2&mode=16mp&quality=95`

ID elemen yang stabil: `#file-input`, `#scale-select` (nilai `2`, `4`, `16mp`), `#start-btn`, `#cancel-btn`, `#status`,
`#results`, `#download-all-btn`, `#progress-bar`. Status halaman ada di `document.body.dataset.state`
(`idle` → `running` → `done`/`cancelled`). Tiap file adalah `#results .item` dengan `data-state`, `data-progress`,
dan setelah selesai `data-width`, `data-height`, `data-bytes`, `data-method` (`ai`/`fallback`/`resize`); tombol unduh
`a.download-link`. API baca-saja: `window.aiUpscaler.results()`, `window.aiUpscaler.items()`, `window.aiUpscaler.engine`.

## Detail teknis

**Asal model.** `models/realesrgan-x4plus.onnx` diekspor sendiri dari bobot resmi `RealESRGAN_x4plus.pth` (rilis
GitHub xinntao/Real-ESRGAN v0.1.0, SHA-256 `4fa0d389…d682f1`) dengan `tools/export_onnx.py`: bobot dimuat `strict=True`
(16.697.987 parameter, semua cocok), opset 17, ukuran H/W dinamis, fp32 (67.051.618 byte, SHA-256 `26ce9e38…eb10e5ca`). Paritas ONNX vs PyTorch
pada crop foto nyata: selisih maksimum 5×10⁻⁶. fp32 dipilih (bukan fp16) karena backend WebGL ONNX Runtime tidak
mendukung bobot fp16, dan ukurannya tetap di bawah batas 100 MB GitHub. Saat memuat, aplikasi menjalankan *self-test*
terhadap output referensi model resmi; backend yang hasilnya menyimpang otomatis dilewati.

**Pipeline per foto.**
1. Decode (orientasi EXIF dihormati, transparansi diratakan ke putih, dikonversi ke sRGB oleh browser).
2. Hitung ukuran target. Jika target ≤ ukuran asli → cukup diperkecil (Lanczos3), tanpa AI.
3. Upscale bikubik (Catmull-Rom) foto asli ke ukuran target → sumber kroma.
4. Real-ESRGAN ×4 ber-tile; hasil 4× di-*stream* per baris langsung ke resampler (Lanczos3 untuk memperkecil ke target,
   bikubik bila target > 4×), sehingga gambar 4× penuh tidak pernah disimpan utuh di memori.
5. Gabungkan: Y dari AI + Cb/Cr dari bikubik (BT.601 full-range, sama seperti JPEG).
6. Encode JPEG via kanvas (sRGB), lalu semua segmen APP1–APP15 (EXIF/XMP/ICC) dan komentar dibuang.

**Urutan backend.** WebGPU → WebGL → WASM. WebGPU ditaruh di depan karena jauh lebih cepat dan backend WebGL ONNX
Runtime sudah berstatus *maintenance mode*. WebGL tetap tersedia (otomatis, atau paksa dengan `?backend=webgl`).
Emulasi GPU software (SwiftShader/llvmpipe) dilewati karena lebih lambat dari WASM.

## Performa & batasan (jujur)

- Real-ESRGAN x4plus berat: ±36 GFLOP per piksel input (≈ 38 TFLOP untuk foto 1024×1024, ditambah ±27% overlap tile).
  Mode 2× dan 16 MP tetap menjalankan model ×4 lalu memperkecil (sama seperti skrip resmi Real-ESRGAN), jadi waktunya sama.
- Hasil ukur ada di bagian **Hasil uji** di bawah. Dengan GPU, foto 1024×1024 selesai dalam hitungan menit atau kurang;
  **tanpa GPU (mode CPU/WASM)** satu foto 1024×1024 bisa memakan waktu ±45 menit.
- Input 4096×4096 dengan AI tidak realistis di browser (±16× lebih berat dari 1024²). Karena itu input di atas
  4,2 MP (2,2 MP di HP) diperkecil dulu sebelum AI (dicatat di hasil; ubah dengan `?maxai=`). Untuk Target 16 MP,
  input yang sudah ≥ 16 MP cukup diperkecil tanpa AI.
- iPhone Safari membatasi kanvas ±16,7 MP: mode 4× hanya bisa untuk input ≤ 1024×1024 di iPhone; 16 MP selalu muat.
- JPEG dari encoder Chrome memakai subsampling kroma 4:2:0 (standar). Di Safari, skala kualitas encoder sedikit berbeda dari IJG.
- WASM multi-thread butuh header COOP/COEP yang tidak disediakan GitHub Pages, jadi mode CPU berjalan 1 thread.

## Hasil uji

Diuji 3 Des 2026 langsung terhadap situs live ini (GitHub Pages + CDN), di Chrome 158 headless pada server Linux
2 core **tanpa GPU**. Aplikasi otomatis melewati WebGPU/WebGL emulasi software (SwiftShader/llvmpipe) dan memakai
CPU/WASM 1 thread. Dua uji berjalan paralel, berbagi CPU yang sama. Foto uji: foto makanan (Pexels) dan lanskap
(Unsplash, berprofil Adobe RGB). Foto uji tidak disertakan di repo.

| Mode | Input | Output | Waktu (CPU, tanpa GPU) |
|---|---|---|---|
| 2× | 1024×1024 | 2048×2048 · 1,18 MB | 28 m 47 d (64 tile, ±27 dtk/tile) |
| Target 16 MP | 1024×1024 | 4000×4000 · 3,23 MB | 28 m 57 d |
| Target 16 MP | 960×640 (3:2, Adobe RGB) | 4899×3266 · 3,13 MB | 16 m 34 d |

- **Dimensi** tepat untuk ketiganya; metode `ai`, tanpa fallback.
- **JPEG**: tabel kuantisasi persis IJG Q95, baseline, subsampling 4:2:0, hanya segmen JFIF, **tanpa EXIF/ICC/XMP**.
- **ZIP**: berisi semua file, identik byte-per-byte dengan unduhan satuan.
- **Warna** (output dikecilkan kembali ke ukuran asli, dibandingkan di CIELAB): ΔE76 rata-rata 1,6–1,9, bias rata-rata
  |Δa|, |Δb| ≤ 0,07 dan |ΔL| ≤ 0,7, artinya tidak ada pergeseran warna. Foto berprofil Adobe RGB dikonversi benar ke sRGB.
- **Ketajaman** vs upscale bikubik biasa: variansi Laplacian 4×–29× lebih tinggi, gradien rata-rata +11% s/d +107%.
  Secara visual butir/tekstur jauh lebih tegas. Ciri Real-ESRGAN: tekstur halus berulang (mis. anyaman) cenderung dihaluskan.
- **Tiling**: output ber-tile vs inferensi satu frame penuh = 45,3 dB, setara dengan noise JPEG Q95 saja (45,3 dB);
  garis sambungan tidak terdeteksi.
- **Fallback**: saat CDN tidak bisa dijangkau, foto tetap selesai (±1 dtk) dengan label *fallback (non-AI)* dan alasan tertulis.
- **Waktu dengan GPU belum diukur** (server uji tidak punya GPU). Perkiraan kasar, *belum terverifikasi*: foto 1024×1024
  butuh ±50 TFLOP; GPU laptop modern lewat WebGPU kemungkinan di kisaran 1–3 menit. Aplikasi menampilkan mesin yang
  dipakai (WebGPU/WebGL/CPU) dan waktu nyata di layar.

Catatan deploy repo ini: GitHub Pages aktif dari branch **`gh-pages`** (root). Setiap perubahan di `main` perlu juga
di-push ke `gh-pages` (`git push origin main:gh-pages`), atau ubah sumber Pages ke `main` di Settings → Pages.

## Struktur repo

```
index.html        UI (bahasa Indonesia)
app.js            Semua logika: antrean, tiling, resampler, warna, fallback, JPEG, ZIP
styles.css        Tampilan (responsif, dark mode)
models/           realesrgan-x4plus.onnx (fp32, 67 MB)
tools/            export_onnx.py — reproduksi ekspor model dari bobot resmi
.nojekyll         Sajikan file apa adanya di GitHub Pages
```

## Lisensi pihak ketiga

- Real-ESRGAN & bobot RealESRGAN_x4plus — BSD 3-Clause, © Xintao Wang.
- ONNX Runtime Web — MIT, © Microsoft (dimuat dari jsDelivr).
- JSZip — MIT/GPLv3 (dimuat dari jsDelivr).
