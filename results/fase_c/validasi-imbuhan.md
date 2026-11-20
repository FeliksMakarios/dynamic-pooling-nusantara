# Fase C: sampel segmentasi imbuhan untuk divalidasi

Acuan batas imbuhan Fase C dibuat otomatis oleh `dtp.morfologi` (stemmer Sastrawi lalu
penyelarasan kata dasar). Berikut 120 kata berimbuhan yang diambil acak dari teks validasi
wiki40b-id (seed 20231109). Mohon tandai kolom terakhir: **ya** bila segmentasinya benar,
atau tulis segmentasi yang benar.

Pada peluluhan (mis. `mem|ukul` dari `pukul`), batas `me|mukul` dan `mem|ukul` sama-sama
diterima saat menghitung metrik, jadi cukup periksa apakah kata dasarnya benar.

Dari 2001 kata unik yang diperiksa, 11 (0.5%) tidak bisa diselaraskan
dan dikeluarkan dari perhitungan batas imbuhan.

| No | Kata | Kata dasar | Segmentasi | Imbuhan | Peluluhan | Benar? |
|---:|---|---|---|---|:---:|---|
| 1 | tampilan | tampil | tampil·an | -an |  | |
| 2 | berbicara | bicara | ber·bicara | ber- |  | |
| 3 | menguntungkan | untung | meng·untung·kan | meN-, -kan |  | |
| 4 | menyesatkan | sesat | meny·esat·kan | meN-, -kan | ya | |
| 5 | bentangan | bentang | bentang·an | -an |  | |
| 6 | perekonomian | ekonomi | per·ekonomi·an | per-, -an |  | |
| 7 | negaranya | negara | negara·nya | -nya |  | |
| 8 | menjunjung | junjung | men·junjung | meN- |  | |
| 9 | mengisi | isi | meng·isi | meN- |  | |
| 10 | menekuni | tekun | men·ekun·i | meN-, -i | ya | |
| 11 | berbagai | bagai | ber·bagai | ber- |  | |
| 12 | persia | sia | per·sia | per- |  | |
| 13 | kelangkaan | langka | ke·langka·an | ke-, -an |  | |
| 14 | menggunaan | guna | meng·guna·an | meN-, -an |  | |
| 15 | kesultanan | sultan | ke·sultan·an | ke-, -an |  | |
| 16 | kegemaran | gemar | ke·gemar·an | ke-, -an |  | |
| 17 | marganya | marga | marga·nya | -nya |  | |
| 18 | kekuatan | kuat | ke·kuat·an | ke-, -an |  | |
| 19 | diproduksi | produksi | di·produksi | di- |  | |
| 20 | berjalannya | jalan | ber·jalan·nya | ber-, -nya |  | |
| 21 | menyokong | sokong | meny·okong | meN- | ya | |
| 22 | bertanya | tanya | ber·tanya | ber- |  | |
| 23 | diundang | undang | di·undang | di- |  | |
| 24 | sosiobiologi | sosiobiolog | sosiobiolog·i | -i |  | |
| 25 | berjanggut | janggut | ber·janggut | ber- |  | |
| 26 | melalui | lalu | me·lalu·i | meN-, -i |  | |
| 27 | pemendekan | pendek | pem·endek·an | peN-, -an | ya | |
| 28 | perpustakaan | pustaka | per·pustaka·an | per-, -an |  | |
| 29 | pengusaha | usaha | peng·usaha | peN- |  | |
| 30 | diterbitkan | terbit | di·terbit·kan | di-, -kan |  | |
| 31 | pembagian | bagi | pem·bagi·an | peN-, -an |  | |
| 32 | larutan | larut | larut·an | -an |  | |
| 33 | berkomunikasi | komunikasi | ber·komunikasi | ber- |  | |
| 34 | cabangnya | cabang | cabang·nya | -nya |  | |
| 35 | sepasang | pasang | se·pasang | se- |  | |
| 36 | penyakit | sakit | peny·akit | peN- | ya | |
| 37 | bermotor | motor | ber·motor | ber- |  | |
| 38 | dilatih | latih | di·latih | di- |  | |
| 39 | seputar | putar | se·putar | se- |  | |
| 40 | dicapit | capit | di·capit | di- |  | |
| 41 | menyimpulkan | simpul | meny·impul·kan | meN-, -kan | ya | |
| 42 | pertahun | tahun | per·tahun | per- |  | |
| 43 | dibandingkan | banding | di·banding·kan | di-, -kan |  | |
| 44 | menegaskan | tegas | men·egas·kan | meN-, -kan | ya | |
| 45 | kehadiran | hadir | ke·hadir·an | ke-, -an |  | |
| 46 | contohnya | contoh | contoh·nya | -nya |  | |
| 47 | terselenggara | selenggara | ter·selenggara | ter- |  | |
| 48 | kawanan | kawan | kawan·an | -an |  | |
| 49 | kejamnya | kejam | kejam·nya | -nya |  | |
| 50 | memutarkan | putar | mem·utar·kan | meN-, -kan | ya | |
| 51 | sumbangkan | sumbang | sumbang·kan | -kan |  | |
| 52 | diberlakukannya | laku | di·ber·laku·kan·nya | di-, ber-, -kan, -nya |  | |
| 53 | ditetapkannya | tetap | di·tetap·kan·nya | di-, -kan, -nya |  | |
| 54 | diinisiasi | inisiasi | di·inisiasi | di- |  | |
| 55 | dinyanyikan | nyanyi | di·nyanyi·kan | di-, -kan |  | |
| 56 | merancang | rancang | me·rancang | meN- |  | |
| 57 | nilainya | nilai | nilai·nya | -nya |  | |
| 58 | menangani | tangan | men·angan·i | meN-, -i | ya | |
| 59 | sayuran | sayur | sayur·an | -an |  | |
| 60 | filmnya | film | film·nya | -nya |  | |
| 61 | berserat | serat | ber·serat | ber- |  | |
| 62 | disiarkan | siar | di·siar·kan | di-, -kan |  | |
| 63 | didukung | dukung | di·dukung | di- |  | |
| 64 | keberuntungan | untung | ke·ber·untung·an | ke-, ber-, -an |  | |
| 65 | dibuatlah | buat | di·buat·lah | di-, -lah |  | |
| 66 | meniru | tiru | men·iru | meN- | ya | |
| 67 | wawasan | wawas | wawas·an | -an |  | |
| 68 | berguna | guna | ber·guna | ber- |  | |
| 69 | sendirinya | sendiri | sendiri·nya | -nya |  | |
| 70 | menurun | turun | men·urun | meN- | ya | |
| 71 | asian | asi | asi·an | -an |  | |
| 72 | dimaksudkan | maksud | di·maksud·kan | di-, -kan |  | |
| 73 | terbuka | buka | ter·buka | ter- |  | |
| 74 | dikenakan | kena | di·kena·kan | di-, -kan |  | |
| 75 | pujaan | puja | puja·an | -an |  | |
| 76 | bertuliskan | tulis | ber·tulis·kan | ber-, -kan |  | |
| 77 | dirasakan | rasa | di·rasa·kan | di-, -kan |  | |
| 78 | menyebarkan | sebar | meny·ebar·kan | meN-, -kan | ya | |
| 79 | saudarinya | saudari | saudari·nya | -nya |  | |
| 80 | wujudnya | wujud | wujud·nya | -nya |  | |
| 81 | bagian | bagi | bagi·an | -an |  | |
| 82 | dimeterai | meterai | di·meterai | di- |  | |
| 83 | barunya | baru | baru·nya | -nya |  | |
| 84 | percobaan | coba | per·coba·an | per-, -an |  | |
| 85 | gumpalan | gumpal | gumpal·an | -an |  | |
| 86 | seimbang | imbang | se·imbang | se- |  | |
| 87 | kutai | kuta | kuta·i | -i |  | |
| 88 | beruntung | untung | ber·untung | ber- |  | |
| 89 | ataukah | atau | atau·kah | -kah |  | |
| 90 | kegiatannya | giat | ke·giat·an·nya | ke-, -an, -nya |  | |
| 91 | masalahnya | masalah | masalah·nya | -nya |  | |
| 92 | mengakui | aku | meng·aku·i | meN-, -i |  | |
| 93 | terlapisi | lapis | ter·lapis·i | ter-, -i |  | |
| 94 | permusuhan | musuh | per·musuh·an | per-, -an |  | |
| 95 | kepemilikan | milik | ke·pe·milik·an | ke-, peN-, -an |  | |
| 96 | pengguna | guna | peng·guna | peN- |  | |
| 97 | dinantikan | nanti | di·nanti·kan | di-, -kan |  | |
| 98 | lakinya | laki | laki·nya | -nya |  | |
| 99 | menyiratkan | sirat | meny·irat·kan | meN-, -kan | ya | |
| 100 | pengemudi | kemudi | peng·emudi | peN- | ya | |
| 101 | berkali | kali | ber·kali | ber- |  | |
| 102 | menjelaskan | jelas | men·jelas·kan | meN-, -kan |  | |
| 103 | diperluas | luas | di·per·luas | di-, per- |  | |
| 104 | bersapaan | sapa | ber·sapa·an | ber-, -an |  | |
| 105 | perguruan | guru | per·guru·an | per-, -an |  | |
| 106 | bermotivasi | motivasi | ber·motivasi | ber- |  | |
| 107 | mengidap | idap | meng·idap | meN- |  | |
| 108 | sayangnya | sayang | sayang·nya | -nya |  | |
| 109 | keagamaan | agama | ke·agama·an | ke-, -an |  | |
| 110 | petani | tani | pe·tani | peN- |  | |
| 111 | panganan | pangan | pangan·an | -an |  | |
| 112 | mencerna | cerna | men·cerna | meN- |  | |
| 113 | setempat | tempat | se·tempat | se- |  | |
| 114 | diciptakan | cipta | di·cipta·kan | di-, -kan |  | |
| 115 | pemborosan | boros | pem·boros·an | peN-, -an |  | |
| 116 | kebahagiaannya | bahagia | ke·bahagia·an·nya | ke-, -an, -nya |  | |
| 117 | kecelakan | cela | ke·cela·kan | ke-, -kan |  | |
| 118 | menebus | tebus | men·ebus | meN- | ya | |
| 119 | dikabulkan | kabul | di·kabul·kan | di-, -kan |  | |
| 120 | beredar | edar | ber·edar | ber- |  | |
