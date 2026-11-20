# Fase C: contoh batas di dalam kata

Kutipan teks dari wiki40b `id` (Guo et al., 2020), turunan Wikipedia bahasa Indonesia,
lisensi CC-BY-SA. Dibuat oleh `dtp.analisis_batas`, disalin dari Drive tanpa perubahan isi.

Tanda `|` adalah batas segmen yang jatuh DI DALAM kata. Batas di spasi dan di
akhir kata tidak ditandai agar mudah dibaca.

## Potongan mulai karakter 1000

```text
morfologi                    has ke|pulau|an se|ribu ¶ dua nol satu tiga nz dua tiga ¶ pem|bentuk|an ¶ seperti asteroid se|cara ke|seluruh|an asteroid ini ter|bentuk dari nebula matahari primordial se|bagai pecah|an planetisimal sesuatu di nebula matahari muda yang
acuan: whitespace            has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruhan asteroid ini terbentuk dari nebula matahari primordial sebagai pecahan planetisimal sesuatu di nebula matahari muda yang 
acuan: Unigram (tokenizer)   has kepulauan seri|bu ¶ dua nol satu tiga n|z dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruhan asteroid ini terbentuk dari nebula matahari primordial sebagai pecahan planetisimal sesuatu di nebula matahari muda yang 
wiki40b-id-entropy-s1        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruh|an asteroid ini ter|bentuk dari nebula ma|tahari primord|ial sebagai pecaha|n pla|n|eti|simal sesuatu di nebula ma|tahari muda yang 
wiki40b-id-entropy-s2        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentuk|an ¶ seperti asteroid secara keseluruhan asteroid ini te|r|bentuk dari nebula mata|hari primor|dial se|bagai p|ecaha|n pla|neti|simal sesu|atu di nebula mata|hari muda yang 
wiki40b-id-entropy-s3        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ se|perti asteroid secara keseluruh|an asteroid ini ter|b|entuk dari nebula matah|ari primordial se|bagai pecahan planeti|sim|al sesu|atu di nebula matah|ari muda yang 
wiki40b-id-gumbel-s1         has kepulauan s|eribu ¶ dua nol s|atu tiga nz dua tiga ¶ pemb|entukan ¶ s|eper|ti as|teroid s|ecara kes|eluruhan as|teroid ini ter|bentuk dari nebula matahari primordial s|ebagai pecahan planetis|imal s|es|uatu di nebula matahari muda yang 
wiki40b-id-gumbel-s2         has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembent|u|kan ¶ sepert|i asteroid secara keseluruhan asteroid ini ter|bentu|k dari nebula mat|ahari primordi|al sebagai pecahan planetisimal sesuatu di nebula mat|ahari muda yang 
wiki40b-id-gumbel-s3         has kepulauan seribu ¶ dua nol sat|u t|iga nz dua t|iga ¶ pembent|ukan ¶ sepert|i ast|eroid secara keseluruhan ast|eroid ini t|erbent|uk dari nebula mat|ahari primordial sebagai pecahan planet|isimal sesuat|u di nebula mat|ahari muda yang 
wiki40b-id-unigram-s1        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruhan asteroid ini terbentuk dari nebula matahari primordial sebagai pecahan planetisimal sesuatu di nebula matahari muda yang 
wiki40b-id-unigram-s2        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruhan asteroid ini terbentuk dari nebula matahari primordial sebagai pecahan planetisimal sesuatu di nebula matahari muda yang 
wiki40b-id-unigram-s3        has kepulauan seribu ¶ dua nol satu tiga nz dua tiga ¶ pembentukan ¶ seperti asteroid secara keseluruhan asteroid ini terbentuk dari nebula matahari primordial sebagai pecahan planetisimal sesuatu di nebula matahari muda yang 
```

## Potongan mulai karakter 50000

```text
morfologi                     ¶ gulfstream iii se|buah jet bisnis yang di|hasil|kan oleh gulfstream aerospace me|rupa|kan varian per|baik|an dari grumman gulfstream ii ¶ gulfstream iii di|bangun di savannah georgia di amerika serikat dan di|rancang se|bagai varia
acuan: whitespace             ¶ gulfstream iii sebuah jet bisnis yang dihasilkan oleh gulfstream aerospace merupakan varian perbaikan dari grumman gulfstream ii ¶ gulfstream iii dibangun di savannah georgia di amerika serikat dan dirancang sebagai varia
acuan: Unigram (tokenizer)    ¶ gu|l|f|st|re|am iii sebuah je|t bisnis yang dihasilkan oleh gu|l|f|st|re|am aero|s|pa|ce merupakan varian perbaikan dari g|rum|man gu|l|f|st|re|am ii ¶ gu|l|f|st|re|am iii dibangun di sa|van|na|h georgia di amerika serikat dan dirancang sebagai varia
wiki40b-id-entropy-s1         ¶ gulfstre|am iii sebuah jet bisnis yang di|hasilkan oleh gulfstream aero|space merupaka|n varia|n per|baikan dari grumman gulfstream ii ¶ gulfstream iii di|bangun di savannah georgia di ameri|ka serikat dan di|rancang sebagai varia
wiki40b-id-entropy-s2         ¶ gulfs|tream iii sebuah jet bisnis yang di|hasilkan oleh gulfs|tream aero|space merupakan varia|n per|baikan dari grumman gulfs|tream ii ¶ gulfs|tream iii di|bangun di savan|nah georgia di ameri|ka serikat dan di|rancang sebagai varia
wiki40b-id-entropy-s3         ¶ gulfstream iii sebuah jet bisnis yang di|hasil|kan oleh gulfstream aero|space merupaka|n varia|n per|baikan dari grumman gulfstream ii ¶ gulfstream iii di|bangun di savan|nah georgia di ameri|ka serikat dan di|rancang sebagai varia
wiki40b-id-gumbel-s1          ¶ gulfstream iii s|ebuah jet bis|nis yang dihas|ilkan oleh gulfstream aeros|pace merupakan varian per|baikan dari grumman gulfstream ii ¶ gulfstream iii dibangun di s|avannah georgia di amerika s|erikat dan dirancang s|ebagai varia
wiki40b-id-gumbel-s2          ¶ gulfstream iii sebuah jet bis|nis yang dihas|ilkan oleh gulfstream aer|ospace merupakan varian per|baikan dari grumman gulfstream ii ¶ gulfstream iii dibangu|n di savannah georgia di amerika serikat dan dirancang sebagai varia
wiki40b-id-gumbel-s3          ¶ gulfst|ream iii sebuah jet bisnis yang dihasilkan oleh gulfst|ream aerospace merupakan varian per|baikan dari grumman gulfst|ream ii ¶ gulfst|ream iii dibangun di savannah georgia di amerika serikat dan dirancang sebagai varia
wiki40b-id-unigram-s1         ¶ gulfstre|am iii sebuah jet bisnis yang dihasilkan oleh gulfstre|am aero|s|pa|ce merupakan varian perbaikan dari grum|man gulfstre|am ii ¶ gulfstre|am iii dibangun di sava|n|nah georgia di amerika serikat dan dirancang sebagai varia
wiki40b-id-unigram-s2         ¶ gulfstre|am iii sebuah jet bisnis yang dihasilkan oleh gulfstre|am aero|s|pa|ce merupakan varian perbaikan dari grum|man gulfstre|am ii ¶ gulfstre|am iii dibangun di sava|n|nah georgia di amerika serikat dan dira|ncang sebagai varia
wiki40b-id-unigram-s3         ¶ gulfstre|am iii sebuah jet bisnis yang dihasilkan oleh gulfstre|am aero|s|pa|ce merupakan varian perbaikan dari grum|man gulfstre|am ii ¶ gulfstre|am iii dibangun di sava|n|nah georgia di amerika serikat dan dirancang sebagai varia
```

## Potongan mulai karakter 120000

```text
morfologi                     nol orang dalam konsolidasi akhir|nya ter|bentuk kepengurusan resmi wapeala periode satu sembilan tujuh sembilan di|mana susun|an peng|urus ter|diri dari dua orang per|wakil|an masing masing fakultas se|jumlah satu enam orang ¶ se
acuan: whitespace             nol orang dalam konsolidasi akhirnya terbentuk kepengurusan resmi wapeala periode satu sembilan tujuh sembilan dimana susunan pengurus terdiri dari dua orang perwakilan masing masing fakultas sejumlah satu enam orang ¶ se
acuan: Unigram (tokenizer)    nol orang dalam kon|s|ol|ida|si akhirnya terbentuk ke|pen|gu|rus|an resmi wa|pe|a|la periode satu sembilan tujuh sembilan dimana susunan pengurus terdiri dari dua orang perwakilan masing masing fakultas sejumlah satu enam orang ¶ se
wiki40b-id-entropy-s1         nol orang dalam kon|solidasi akhir|nya ter|bentuk kepengurusan resmi wapeala per|iode satu sembilan tujuh sembilan dimana susunan pen|gurus ter|diri dari dua orang per|wakilan masing masing fakulta|s sejumlah satu enam orang ¶ se
wiki40b-id-entropy-s2         nol orang dalam konsoli|dasi akhir|nya ter|bentuk kepengurusan resmi wapeala per|iode satu sembilan tujuh sembilan dimana susunan pen|gurus ter|diri dari dua orang per|wakilan masing masing fakulta|s sejumlah satu enam orang ¶ se
wiki40b-id-entropy-s3         nol orang dalam konsolidasi akhir|nya ter|bentuk kepengurusan resmi wapeala per|iode satu sembilan tujuh sembil|an dimana susunan pen|gurus ter|diri dari dua orang per|wakila|n masing masing fakulta|s sejumlah satu enam orang ¶ se
wiki40b-id-gumbel-s1          nol orang dalam kons|olidas|i akhirnya ter|bentuk kepeng|urus|an res|mi wapeala per|iode s|atu s|embilan tujuh s|embilan dimana s|us|unan peng|urus ter|diri dari dua orang per|wakilan mas|ing mas|ing fakultas s|ejumlah s|atu enam orang ¶ s|e
wiki40b-id-gumbel-s2          nol orang dalam konso|lidas|i akhirny|a ter|bentu|k kepengu|r|usan resmi wapeala per|iode satu sembilan tujuh sembilan dimana susunan pengu|r|us ter|diri dari dua orang per|wakilan mas|ing mas|ing fakultas sejumlah satu enam orang ¶ se
wiki40b-id-gumbel-s3          nol orang dalam konsolidasi akhirnya t|erbent|uk kepengurusan resmi wapeala per|iode sat|u sembilan t|ujuh sembilan dimana susunan pengurus t|erdiri dari dua orang per|wakilan mas|ing mas|ing fakult|as sejumlah sat|u enam orang ¶ se
wiki40b-id-unigram-s1         nol orang dalam konsol|ida|si akhirnya terbentuk kepengu|rus|an resmi wapeal|a periode satu sembilan tujuh sembilan dimana susunan pengurus terdiri dari dua orang perwakilan masing masing fakultas sejumlah satu enam orang ¶ se
wiki40b-id-unigram-s2         nol orang dalam konsolida|si akhirnya terbentuk kepengu|rus|an resmi wapeala periode satu sembilan tujuh sembilan dimana susunan pengurus terdiri dari dua orang perwakilan masing masing fakultas sejumlah satu enam orang ¶ se
wiki40b-id-unigram-s3         nol orang dalam konsol|idasi akhirnya terbentuk kepengurus|an resmi wapeala periode satu sembilan tujuh sembilan dimana susunan pengurus terdiri dari dua orang perwakilan masing masing fakultas sejumlah satu enam orang ¶ se
```
