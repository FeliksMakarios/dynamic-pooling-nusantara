# Komponen inti Dynamic Token Pooling, dijelaskan lalu ditunjukkan kodenya

Setiap bagian dimulai dengan penjelasan sederhana (apa dan kenapa), lalu potongan
kode dari `src/dtp/`. Semua kode ditulis ulang dari makalah, bukan disalin dari
repo resmi (lihat [audit lisensi](03-lisensi-data-dan-kode.md)).

Konvensi: tensor berbentuk `(B, L, D)` (batch, panjang, dimensi). `b[:, t] = 1`
berarti segmen **ditutup setelah** karakter t.

---

## 1. Pooling dan upsampling (`pooling.py`)

### Apa yang dilakukan

Contoh enam karakter `ab_cd_` (garis bawah = spasi) dengan batas whitespace:

```
t      : 0 1 2 3 4 5
teks   : a b _ c d _
b      : 0 0 1 0 0 1
segmen : 0 0 0 1 1 1
```

**Downsample** merata-ratakan vektor h dalam setiap segmen yang sudah ditutup,
lalu menaruh satu vektor *null* yang dipelajari di depan:
`s = [null, rata(h0,h1,h2), rata(h3,h4,h5)]`. Blok tengah (8 lapisan) bekerja
pada 3 posisi, bukan 6.

**Upsample** mengembalikan hasil blok tengah ke 6 posisi. Aturannya:
karakter t menerima `s'[m_t]` dengan `m_t` = jumlah batas sampai dan termasuk t.

```
t   : 0     1     2      3      4      5
m_t : 0     0     1      1      1      2
dapat: null  null  seg 1  seg 1  seg 1  seg 2
```

### Kenapa aturannya begitu

Model bahasa hanya boleh memakai karakter di masa lalu untuk menebak karakter
berikutnya. Vektor `seg 1` adalah rata-rata `a b _`. Karakter `a` (t=0) tidak
boleh menerima `seg 1` karena isinya memuat `b` dan `_` yang belum terlihat.
Karakter `_` (t=2) boleh, karena seluruh isi segmen 1 ada di posisi ≤ 2.
Karakter `c` (t=3) menerima `seg 1`, bukan `seg 2`, karena `seg 2` memuat `d`.

Segmen terakhir yang belum ditutup tidak pernah di-pool. Tidak ada karakter yang
boleh menerimanya, jadi menghitungnya hanya membuang compute.

### Bagaimana gradien sampai ke batas

Pada Gumbel, batas b dipelajari, jadi pooling harus bisa diturunkan terhadap b.
Triknya: nomor segmen dihitung dengan `cumsum(b)`, yang terdiferensiasi. Matriks
keanggotaan diisi `1 - (j - nomor_segmen)` di sel yang tepat. Nilainya tetap
persis 1, tetapi turunannya terhadap nomor segmen tidak nol.

**Gradien hanya boleh masuk lewat downsample, tidak lewat upsample.** Di
downsample, matriks dinormalisasi per segmen (dibagi jumlah anggota), sehingga
gradien ke b berbentuk `(h_t - rata-rata segmen) / ukuran segmen`. Gradien ini
kecil dan berpusat di nol. Di upsample, kode resmi juga menormalisasi per baris.
Karena setiap baris hanya punya satu sel bernilai 1, normalisasi itu berbentuk
`v / v` dan gradiennya terhadap b praktis nol.

Versi pertama kode ini lupa normalisasi itu. Akibatnya gradien ke b_i menjadi
jumlah atas semua posisi t ≥ i, sehingga membesar seiring panjang urutan. Pada
L = 1024 gradien palsu ini sudah sama besar dengan gradien prior Binomial, dan
pada L = 2048 lebih besar lagi. Di run text8 pertama di L4, jumlah batas Gumbel
melonjak antara "hampir semua posisi" (SF 1,3) dan "tidak ada batas" (SF 2048),
dan tidak pernah menetap di sekitar α = 0,2. Perbaikannya: indeks upsample
dilepas dari graf gradien (`b.detach()`). Gradiennya kini identik dengan versi
resmi. Pelajaran pentingnya: dua implementasi bisa memberi keluaran maju yang sama
persis tetapi gradien yang sangat berbeda.

### Kodenya

```python
def _membership(index, n_groups):
    groups = torch.arange(n_groups, device=index.device, dtype=index.dtype)
    diff = groups.view(1, 1, -1) - index.unsqueeze(-1)          # (B, L, G)
    hit = diff.detach() == 0
    return torch.where(hit, 1.0 - diff, torch.zeros_like(diff))

def downsample(h, b, null_group):
    seg = b.cumsum(dim=1) - b                                    # nomor segmen tiap karakter
    n_closed = int(b.detach().sum(dim=1).max().item())
    ...
    m = _membership(seg, n_closed)                               # (B, L, S)
    m = m / (m.sum(dim=1, keepdim=True) + 1e-9)                  # rata-rata per kolom
    pooled = torch.einsum("bls,bld->bsd", m, h)
    return torch.cat([null, pooled], dim=1)

def upsample(s, b):
    idx = b.detach().cumsum(dim=1)                               # m_t, tanpa gradien ke b
    m = _membership(idx, s.size(1))
    return torch.einsum("bls,bsd->bld", m, s)
```

### Bagaimana kita tahu ini benar

`tests/test_dtp.py` memeriksa contoh di atas secara persis, dan
`dtp.evaluate.autoregressive_leak` mengubah karakter di posisi t lalu memastikan
prediksi di posisi < t tidak berubah sama sekali. Untuk memastikan ujinya
sendiri tidak "selalu lulus", saya sengaja menanam dua bug (upsample memakai
segmen berikutnya, dan pooling ikut menghitung segmen yang belum ditutup).
Kedua bug itu menghasilkan selisih sekitar 0,3, sedangkan kode yang benar
memberi 0.

---

## 2. Boundary predictor (`boundary.py`)

### Apa dan kenapa

MLP dua lapis (512 → 2048 → 1) yang membaca vektor h_t dari blok pertama dan
mengeluarkan satu angka: logit peluang karakter t menutup segmen. Karena blok
pertama kausal, h_t hanya berisi informasi dari karakter ≤ t. Jadi keputusan
batas juga hanya memakai masa lalu, dan model tetap autoregresif.

Varian Unigram dan entropy memakai `b = 1[logit > 0]` (sama dengan
`sigmoid > 0,5`) tanpa gradien ke pooling. Predictor belajar hanya dari loss
supervisi. Varian Gumbel memakai bagian 3.

```python
class BoundaryPredictor(nn.Module):
    def __init__(self, d_model, d_inner):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_model, d_inner), nn.GELU(),
                                 nn.Linear(d_inner, 1))

    def forward(self, h):
        with torch.autocast(device_type=h.device.type, enabled=False):
            return self.mlp(h.float()).squeeze(-1)               # (B, L) logit
```

Predictor dijalankan dalam float32 karena noise Gumbel dan sigmoid di dekat 0
dan 1 sensitif terhadap presisi bf16.

---

## 3. Gumbel-Sigmoid (`gumbel_sigmoid`)

### Apa yang dilakukan

Kita ingin mengambil sampel b_t ~ Bernoulli(p_t) tetapi tetap bisa menurunkan
loss terhadap p_t. Caranya:

1. Ambil noise logistik `log u - log(1 - u)`, dengan u acak seragam di (0, 1).
2. `soft = sigmoid((logit + noise) / τ)`. Dengan τ = 0,5, nilainya condong ke 0 atau 1.
3. `hard = 1[soft > 0,5]`. Ini sampel Bernoulli yang sah: peluang `hard = 1`
   persis sama dengan p_t.
4. Straight-through: `hard - soft.detach() + soft`. Saat maju nilainya `hard`
   (0 atau 1), saat mundur gradiennya gradien `soft`.

### Kenapa

Batas itu diskret. Tanpa trik ini, loss bahasa tidak bisa memberi tahu predictor
"batas di sini membantu". Estimator ini bias (gradien `soft` bukan gradien
sebenarnya dari keputusan diskret), dan makalah mengakuinya. Alternatif tanpa
bias (score function, REINFORCE) variansnya terlalu tinggi.

```python
def gumbel_sigmoid(logits, temperature, threshold=0.5):
    u = torch.rand_like(logits).clamp_(1e-6, 1 - 1e-6)
    noise = torch.log(u) - torch.log1p(-u)
    soft = torch.sigmoid((logits + noise) / temperature)
    hard = (soft > threshold).to(soft.dtype)
    return soft, hard - soft.detach() + soft
```

### Catatan tentang evaluasi

Saat evaluasi, makalah membulatkan p_t secara deterministik, sedangkan kode resmi
tetap mengambil sampel. Keduanya bisa sangat berbeda: bila predictor belajar
p_t sekitar 0,2 di semua posisi, sampling memberi 20% batas tetapi pembulatan
memberi 0% batas. Ini benar-benar terjadi pada uji model mini kita (SF latih 2,0,
SF evaluasi dengan ambang 128, alias tidak ada batas). `final.json` karena itu
mencatat keduanya: `test_bpc` (ambang) dan `test_bpc_sampled`.

---

## 4. Prior Binomial (`binomial_prior_loss`)

### Apa dan kenapa

Tanpa rem, Gumbel cenderung menaruh batas di mana-mana. Itu sama dengan tidak
memendekkan, yang paling mudah untuk loss bahasa. Prior Binomial menghukum
jumlah batas k yang jauh dari α·L:

loss = −log [ C(L, k) · α^k · (1 − α)^(L − k) ] / L

Untuk L = 2048 dan α = 0,2, loss minimum di sekitar k = 410 batas, yaitu
SF sekitar 5. Karena k adalah jumlah `hard` yang membawa gradien straight-through,
loss ini mendorong logit naik bila batas terlalu sedikit dan turun bila terlalu
banyak.

```python
def binomial_prior_loss(hard, alpha):
    L = hard.size(-1)
    k = hard.sum(dim=-1)
    log_comb = math.lgamma(L + 1) - torch.lgamma(k + 1) - torch.lgamma(L - k + 1)
    log_prob = log_comb + k * math.log(alpha) + (L - k) * math.log1p(-alpha)
    return -(log_prob / L).mean()
```

Pemilihan α untuk bahasa Indonesia: SF whitespace di wiki40b-id adalah 6,87 dan
SF Unigram-5000 adalah 4,91. α = 0,2 (SF sekitar 5) menempatkan Gumbel di antara
keduanya, sebanding dengan Unigram.

---

## 5. Supervisi entropy spikes (`entropy_spike_targets`)

### Apa yang dilakukan

Untuk setiap posisi, hitung entropi distribusi tebakan karakter berikutnya:
H_t = −Σ p log p. Tandai t sebagai batas jika H_t lebih besar daripada H di
k = 2 posisi sebelumnya. Target ini dipakai untuk melatih predictor dengan BCE.

### Kenapa

Setelah spasi, model tidak tahu kata apa yang datang, jadi entropinya melonjak.
Di tengah kata `pemerin...`, lanjutannya hampir pasti, jadi entropinya rendah.
Lonjakan entropi menandai "awal satuan yang sulit ditebak", tanpa perlu tahu
apa itu spasi atau kata. Untuk bahasa Indonesia, pertanyaan Fase C adalah apakah
lonjakan juga muncul setelah prefiks seperti `meN-`, `di-`, `ber-`, atau sebelum
sufiks `-kan`, `-an`, `-nya`.

```python
def entropy_spike_targets(logits, window):
    with torch.no_grad():
        logp = F.log_softmax(logits.float(), dim=-1)
        H = -(logp.exp() * logp).sum(dim=-1)                     # (B, L)
        spike = torch.ones_like(H, dtype=torch.bool)
        for i in range(1, window + 1):
            spike[:, i:] &= H[:, i:] > H[:, :-i]
    return spike.float()
```

Target dihitung tanpa gradien dari logit model itu sendiri. Model mengawasi
dirinya sendiri, dan target berubah seiring model membaik.

### Satu perbedaan dengan kode resmi

Kode resmi memasukkan probabilitas (hasil sigmoid) ke `BCEWithLogitsLoss`,
sehingga sigmoid diterapkan dua kali. Akibatnya prediksi efektif terkurung di
rentang (0,5; 0,73) dan gradiennya lebih kecil. Kita menghitung BCE pada logit
seperti yang dimaksud makalah. Perilaku resmi bisa diaktifkan dengan
`model.bce_on_probs=true` bila anggaran memungkinkan untuk ablasi.

---

## 6. Hal lain yang perlu diketahui

- **Atensi relatif Transformer-XL** (`model.py`): skor atensi dijumlahkan dari
  bagian konten dan bagian posisi relatif, dengan trik `rel_shift`. Blok tengah
  memakai posisi relatif di ruang segmen, bukan ruang karakter.
- **bf16** dipakai alih-alih fp16 seperti kode resmi. A100 mendukung bf16 dan
  tidak butuh GradScaler.
- **Resume** dari checkpoint terbukti tepat: run yang diputus paksa di langkah 10
  lalu dilanjutkan memberi BPC uji yang identik sampai digit terakhir dengan run
  tanpa putus.
