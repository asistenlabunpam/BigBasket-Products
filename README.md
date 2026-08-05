# Panduan Program Analisis Produk BigBasket

Dokumen ini menjelaskan program analisis data produk pada supermarket online BigBasket. Program ini menggunakan teknik kecerdasan buatan untuk mengolah data produk secara otomatis.

---

## Penjelasan Sederhana Program

Program ini melakukan 2 tugas utama:
1. Klasifikasi Kategori Produk: Memprediksi kategori produk (seperti produk kecantikan, makanan impor, alat rumah tangga, dll.) berdasarkan nama produk dan merk.
2. Prediksi Harga Jual (Regresi): Memprediksi berapa harga jual suatu produk berdasarkan harga pasaran, persentase diskon, rating pembeli, dan kategori produk.

---

## Sumber Dataset Asli (External Link)

- Nama Dataset: BigBasket Products Dataset
- Penulis / Author Asli: Surakshith / BigBasket
- URL Sumber Asli: [https://www.kaggle.com/datasets/surakshith/bigbasket-products](https://www.kaggle.com/datasets/chinmayshanbhag/big-basket-products)

---

## Daftar File dalam Folder Ini

- BigBasket-Products.csv: Data mentah berisi daftar produk, harga, diskon, rating, dan kategori produk.
- app.ipynb: Program versi Jupyter Notebook (tampilan interaktif dengan tabel dan grafik).
- main.py: Program versi skrip Python biasa (bisa dijalankan langsung lewat terminal).
- README.md: File petunjuk penggunaan ini.

---

## Panduan Cara Menjalankan Program

### Cara 1: Jalankan lewat Terminal (Sangat Mudah)
1. Buka Terminal atau Command Prompt di komputer Anda.
2. Pastikan Anda berada di folder BigBasket-Products.
3. Jalankan perintah:
   python main.py
4. Hasil pengujian dan akurasi prediksi akan langsung muncul di layar.

### Cara 2: Buka lewat Jupyter Notebook / VS Code
1. Buka aplikasi Jupyter Notebook atau VS Code.
2. Pilih dan buka file app.ipynb.
3. Klik tombol Run All Cells untuk menjalankan seluruh langkah program dari awal sampai akhir.
