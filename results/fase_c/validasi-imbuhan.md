# Fase C: sampel segmentasi imbuhan untuk divalidasi

Acuan batas imbuhan Fase C dibuat otomatis oleh `dtp.morfologi` (stemmer Sastrawi lalu
penyelarasan kata dasar). Berikut 120 kata berimbuhan yang diambil acak dari teks validasi
wiki40b-id (seed 20231109). Kolom terakhir diisi oleh validator manusia (penutur asli
bahasa Indonesia, 20 November 2026): **ya** bila segmentasinya benar, atau segmentasi yang
benar.

Pada peluluhan (mis. `mem|ukul` dari `pukul`), batas `me|mukul` dan `mem|ukul` sama-sama
diterima saat menghitung metrik, jadi cukup periksa apakah kata dasarnya benar.

Dari 2001 kata unik yang diperiksa, 11 (0.5%) tidak bisa diselaraskan
dan dikeluarkan dari perhitungan batas imbuhan.

## Hasil validasi

**115 dari 120 benar. Tingkat kesalahan acuan 5/120 = 4,2%** (interval Wilson 95%:
1,8% sampai 9,4%).

| No | Kata | Acuan stemmer | Koreksi | Jenis kesalahan |
|---:|---|---|---|---|
| 12 | persia | per·sia | persia | nama diri, awalan palsu `per-` |
| 71 | asian | asi·an | asian | kata asing, akhiran palsu `-an` |
| 87 | kutai | kuta·i | kutai | nama diri, akhiran palsu `-i` |
| 24 | sosiobiologi | sosiobiolog·i | sosio·biologi | kata asing, akhiran palsu `-i` (sosio·biologi adalah pemajemukan, bukan imbuhan) |
| 14 | menggunaan | meng·guna·an | meng·guna·kan | salah ketik di sumber (maksudnya `menggunakan`) |

Pola kesalahannya seragam: **semua berupa imbuhan palsu, tidak ada batas imbuhan yang
terlewat**. Empat dari lima kasus adalah nama diri atau kata asing yang kebetulan berakhiran
`-an`/`-i` atau berawalan `per-`. Kasus kelima berasal dari salah ketik di teks sumber. Untuk
bentuk permukaan `menggunaan`, batas `meng|guna` tetap benar, hanya akhirannya yang keliru.
Dari 15 kasus peluluhan, semuanya benar.

Dampaknya pada Fase C: imbuhan palsu menambah sedikit posisi "imbuhan" yang sebenarnya
bagian dari kata dasar. Ini sedikit menaikkan peluang acak dan bisa menghitung batas model di
posisi itu sebagai kena imbuhan. Dengan porsi sekitar 4%, pengaruhnya kecil dibanding
selisih yang diukur. Teks wiki40b-id sudah dijadikan huruf kecil, jadi nama diri tidak bisa
disaring lewat huruf kapital.

## Tabel lengkap

| No | Kata | Kata dasar | Segmentasi | Imbuhan | Peluluhan | Benar? |
|---:|---|---|---|---|:---:|---|
| 1 | tampilan | tampil | tampil·an | -an |  | ya |
| 2 | berbicara | bicara | ber·bicara | ber- |  | ya |
| 3 | menguntungkan | untung | meng·untung·kan | meN-, -kan |  | ya |
| 4 | menyesatkan | sesat | meny·esat·kan | meN-, -kan | ya | ya |
| 5 | bentangan | bentang | bentang·an | -an |  | ya |
| 6 | perekonomian | ekonomi | per·ekonomi·an | per-, -an |  | ya |
| 7 | negaranya | negara | negara·nya | -nya |  | ya |
| 8 | menjunjung | junjung | men·junjung | meN- |  | ya |
| 9 | mengisi | isi | meng·isi | meN- |  | ya |
| 10 | menekuni | tekun | men·ekun·i | meN-, -i | ya | ya |
| 11 | berbagai | bagai | ber·bagai | ber- |  | ya |
| 12 | persia | sia | per·sia | per- |  | `persia` |
| 13 | kelangkaan | langka | ke·langka·an | ke-, -an |  | ya |
| 14 | menggunaan | guna | meng·guna·an | meN-, -an |  | `meng·guna·kan` |
| 15 | kesultanan | sultan | ke·sultan·an | ke-, -an |  | ya |
| 16 | kegemaran | gemar | ke·gemar·an | ke-, -an |  | ya |
| 17 | marganya | marga | marga·nya | -nya |  | ya |
| 18 | kekuatan | kuat | ke·kuat·an | ke-, -an |  | ya |
| 19 | diproduksi | produksi | di·produksi | di- |  | ya |
| 20 | berjalannya | jalan | ber·jalan·nya | ber-, -nya |  | ya |
| 21 | menyokong | sokong | meny·okong | meN- | ya | ya |
| 22 | bertanya | tanya | ber·tanya | ber- |  | ya |
| 23 | diundang | undang | di·undang | di- |  | ya |
| 24 | sosiobiologi | sosiobiolog | sosiobiolog·i | -i |  | `sosio·biologi` |
| 25 | berjanggut | janggut | ber·janggut | ber- |  | ya |
| 26 | melalui | lalu | me·lalu·i | meN-, -i |  | ya |
| 27 | pemendekan | pendek | pem·endek·an | peN-, -an | ya | ya |
| 28 | perpustakaan | pustaka | per·pustaka·an | per-, -an |  | ya |
| 29 | pengusaha | usaha | peng·usaha | peN- |  | ya |
| 30 | diterbitkan | terbit | di·terbit·kan | di-, -kan |  | ya |
| 31 | pembagian | bagi | pem·bagi·an | peN-, -an |  | ya |
| 32 | larutan | larut | larut·an | -an |  | ya |
| 33 | berkomunikasi | komunikasi | ber·komunikasi | ber- |  | ya |
| 34 | cabangnya | cabang | cabang·nya | -nya |  | ya |
| 35 | sepasang | pasang | se·pasang | se- |  | ya |
| 36 | penyakit | sakit | peny·akit | peN- | ya | ya |
| 37 | bermotor | motor | ber·motor | ber- |  | ya |
| 38 | dilatih | latih | di·latih | di- |  | ya |
| 39 | seputar | putar | se·putar | se- |  | ya |
| 40 | dicapit | capit | di·capit | di- |  | ya |
| 41 | menyimpulkan | simpul | meny·impul·kan | meN-, -kan | ya | ya |
| 42 | pertahun | tahun | per·tahun | per- |  | ya |
| 43 | dibandingkan | banding | di·banding·kan | di-, -kan |  | ya |
| 44 | menegaskan | tegas | men·egas·kan | meN-, -kan | ya | ya |
| 45 | kehadiran | hadir | ke·hadir·an | ke-, -an |  | ya |
| 46 | contohnya | contoh | contoh·nya | -nya |  | ya |
| 47 | terselenggara | selenggara | ter·selenggara | ter- |  | ya |
| 48 | kawanan | kawan | kawan·an | -an |  | ya |
| 49 | kejamnya | kejam | kejam·nya | -nya |  | ya |
| 50 | memutarkan | putar | mem·utar·kan | meN-, -kan | ya | ya |
| 51 | sumbangkan | sumbang | sumbang·kan | -kan |  | ya |
| 52 | diberlakukannya | laku | di·ber·laku·kan·nya | di-, ber-, -kan, -nya |  | ya |
| 53 | ditetapkannya | tetap | di·tetap·kan·nya | di-, -kan, -nya |  | ya |
| 54 | diinisiasi | inisiasi | di·inisiasi | di- |  | ya |
| 55 | dinyanyikan | nyanyi | di·nyanyi·kan | di-, -kan |  | ya |
| 56 | merancang | rancang | me·rancang | meN- |  | ya |
| 57 | nilainya | nilai | nilai·nya | -nya |  | ya |
| 58 | menangani | tangan | men·angan·i | meN-, -i | ya | ya |
| 59 | sayuran | sayur | sayur·an | -an |  | ya |
| 60 | filmnya | film | film·nya | -nya |  | ya |
| 61 | berserat | serat | ber·serat | ber- |  | ya |
| 62 | disiarkan | siar | di·siar·kan | di-, -kan |  | ya |
| 63 | didukung | dukung | di·dukung | di- |  | ya |
| 64 | keberuntungan | untung | ke·ber·untung·an | ke-, ber-, -an |  | ya |
| 65 | dibuatlah | buat | di·buat·lah | di-, -lah |  | ya |
| 66 | meniru | tiru | men·iru | meN- | ya | ya |
| 67 | wawasan | wawas | wawas·an | -an |  | ya |
| 68 | berguna | guna | ber·guna | ber- |  | ya |
| 69 | sendirinya | sendiri | sendiri·nya | -nya |  | ya |
| 70 | menurun | turun | men·urun | meN- | ya | ya |
| 71 | asian | asi | asi·an | -an |  | `asian` |
| 72 | dimaksudkan | maksud | di·maksud·kan | di-, -kan |  | ya |
| 73 | terbuka | buka | ter·buka | ter- |  | ya |
| 74 | dikenakan | kena | di·kena·kan | di-, -kan |  | ya |
| 75 | pujaan | puja | puja·an | -an |  | ya |
| 76 | bertuliskan | tulis | ber·tulis·kan | ber-, -kan |  | ya |
| 77 | dirasakan | rasa | di·rasa·kan | di-, -kan |  | ya |
| 78 | menyebarkan | sebar | meny·ebar·kan | meN-, -kan | ya | ya |
| 79 | saudarinya | saudari | saudari·nya | -nya |  | ya |
| 80 | wujudnya | wujud | wujud·nya | -nya |  | ya |
| 81 | bagian | bagi | bagi·an | -an |  | ya |
| 82 | dimeterai | meterai | di·meterai | di- |  | ya |
| 83 | barunya | baru | baru·nya | -nya |  | ya |
| 84 | percobaan | coba | per·coba·an | per-, -an |  | ya |
| 85 | gumpalan | gumpal | gumpal·an | -an |  | ya |
| 86 | seimbang | imbang | se·imbang | se- |  | ya |
| 87 | kutai | kuta | kuta·i | -i |  | `kutai` |
| 88 | beruntung | untung | ber·untung | ber- |  | ya |
| 89 | ataukah | atau | atau·kah | -kah |  | ya |
| 90 | kegiatannya | giat | ke·giat·an·nya | ke-, -an, -nya |  | ya |
| 91 | masalahnya | masalah | masalah·nya | -nya |  | ya |
| 92 | mengakui | aku | meng·aku·i | meN-, -i |  | ya |
| 93 | terlapisi | lapis | ter·lapis·i | ter-, -i |  | ya |
| 94 | permusuhan | musuh | per·musuh·an | per-, -an |  | ya |
| 95 | kepemilikan | milik | ke·pe·milik·an | ke-, peN-, -an |  | ya |
| 96 | pengguna | guna | peng·guna | peN- |  | ya |
| 97 | dinantikan | nanti | di·nanti·kan | di-, -kan |  | ya |
| 98 | lakinya | laki | laki·nya | -nya |  | ya |
| 99 | menyiratkan | sirat | meny·irat·kan | meN-, -kan | ya | ya |
| 100 | pengemudi | kemudi | peng·emudi | peN- | ya | ya |
| 101 | berkali | kali | ber·kali | ber- |  | ya |
| 102 | menjelaskan | jelas | men·jelas·kan | meN-, -kan |  | ya |
| 103 | diperluas | luas | di·per·luas | di-, per- |  | ya |
| 104 | bersapaan | sapa | ber·sapa·an | ber-, -an |  | ya |
| 105 | perguruan | guru | per·guru·an | per-, -an |  | ya |
| 106 | bermotivasi | motivasi | ber·motivasi | ber- |  | ya |
| 107 | mengidap | idap | meng·idap | meN- |  | ya |
| 108 | sayangnya | sayang | sayang·nya | -nya |  | ya |
| 109 | keagamaan | agama | ke·agama·an | ke-, -an |  | ya |
| 110 | petani | tani | pe·tani | peN- |  | ya |
| 111 | panganan | pangan | pangan·an | -an |  | ya |
| 112 | mencerna | cerna | men·cerna | meN- |  | ya |
| 113 | setempat | tempat | se·tempat | se- |  | ya |
| 114 | diciptakan | cipta | di·cipta·kan | di-, -kan |  | ya |
| 115 | pemborosan | boros | pem·boros·an | peN-, -an |  | ya |
| 116 | kebahagiaannya | bahagia | ke·bahagia·an·nya | ke-, -an, -nya |  | ya |
| 117 | kecelakan | cela | ke·cela·kan | ke-, -kan |  | ya |
| 118 | menebus | tebus | men·ebus | meN- | ya | ya |
| 119 | dikabulkan | kabul | di·kabul·kan | di-, -kan |  | ya |
| 120 | beredar | edar | ber·edar | ber- |  | ya |
