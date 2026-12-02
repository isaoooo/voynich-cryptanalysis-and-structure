# Third-Party Data & Software Notices

This repository includes reference benchmark files and preprocessed linguistic corpora from the following open academic sources. All original licenses and required citations are preserved below.

---

## 1. The Naibbe Cipher Official Reference Files (`data/greshko_naibbe/`)

Source: https://github.com/greshko/naibbe-cipher  
Citation (required per license):
> Greshko, Michael A. (2025). The Naibbe cipher: a substitution cipher that encrypts Latin and Italian as Voynich Manuscript-like ciphertext. *Cryptologia*. https://doi.org/10.1080/01611194.2025.2566408

License (Modified MIT License):
```text
Copyright (c) 2025, Michael A. Greshko.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software, datasets, and associated documentation files (the "Software
and Datasets"), to deal in the Software and Datasets without restriction,
including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software and Datasets, and to
permit persons to whom the Software is furnished to do so, subject to the
following conditions:

- The above copyright notice and this permission notice shall be included
  in all copies or substantial portions of the Software and Datasets.
- Any publications making use of the Software and Datasets, or any substantial
  portions thereof, shall cite the Software and Datasets's original publication:

> Greshko, Michael A. (2025). The Naibbe cipher: a substitution cipher that encrypts
Latin and Italian as Voynich Manuscript-like ciphertext.
Cryptologia. https://doi.org/10.1080/01611194.2025.2566408

THE SOFTWARE AND DATASETS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE AND DATASETS.
```

---

## 2. Voynich Manuscript IVTFF 2.0 Transliterations (`data/ZL3b-n.txt` & `data/transcriptions/`)

Source: *Voynich.nu* Interlinear / IVTFF 2.0 Archive curated by René Zandbergen & Gabriel Landini (https://www.voynich.nu/transcr.html):
- **`ZL3b-n.txt`**: René Zandbergen & Gabriel Landini, EVA transliteration (Version 3b, May 2025, EVMT project).
- **`IT2a-n.txt`**: Takeshi Takahashi (1999), independent complete manuscript visual transcription in EVA, converted to IVTFF 2.0 (`IT2a-n.txt`).
- **`FG2a-n.txt`**: First Study Group / William F. Friedman team (1970s), transcribed in the native First Study Group (FSG) alphabet, digitized by Jim Reeds and converted to IVTFF 2.0 (`FG2a-n.txt`).
- **`CD2a-n.txt`**: Prescott Currier & Mary D'Imperio (1970s), transcribed in the native Currier alphabet and converted to IVTFF 2.0 (`CD2a-n.txt`).

---

## 3. Historical Reference Corpora (`data/corpora_compact/`)

- **Latin Medical Prose (`celsus_latin_words.txt`)**: Tokenized from Aulus Cornelius Celsus, *De Medicina* (Books I–VIII), Perseus Digital Library (CC BY-SA 3.0 / Public Domain classical text).
- **Old Italian (`italian_old_words.txt`)**: Tokenized from Universal Dependencies `UD_Italian-Old` (Dante Alighieri, *Divina Commedia* / early Florentine texts, CC BY-NC-SA 4.0 / Public Domain classical text).
- **Mandarin Syllable Readings (`pinyin_mandarin.tsv`)**: Derived from `mozillazg/pinyin-data` (MIT License) and Unicode Unihan Database (`Unihan_Readings.txt`, Unicode License v3).
- **Classical Chinese Materia Medica (`bencao_train.txt`, `shennong_test.txt`)**: Public-domain classical texts *Shennong Bencao Jing* (神農本草經), *Bencao Gangmu* (本草綱目), and *Shanghan Zabing Lun* (傷寒雜病論).
- **Medieval Herbal, Recipe & Architectural Control Latin (`medieval_herbal_and_recipe_latin.json`)**: Tokenized from public-domain Latin editions hosted on Latin Wikisource (`https://la.wikisource.org`, Public Domain / CC BY-SA 4.0): Odo Magdunensis (*Macer Floridus*, *De viribus herbarum*, 11th c.), Pliny the Elder (*Naturalis Historia*, Books XXV–XXVI), Isidore of Seville (*Etymologiae*, Book XVII), Apicius (*De Re Coquinaria*, Books I–III), and Vitruvius (*De Architectura*, Book II).

---

## 4. Yale Beinecke MS 408 Digital Facsimile Derived Descriptors (`data/ms408_*.json`)

- **`ms408_folio_visual_descriptors.json` & `ms408_line_margins_and_dinov2.json`**: Extracted from the public-domain high-resolution digital facsimile of MS 408 (*The Voynich Manuscript*) courtesy of Yale University's Beinecke Rare Book and Manuscript Library (`https://collections.library.yale.edu/catalog/2002046`, Public Domain). `DINOv2-ViT-S/14` visual features were computed using Meta AI's open `dinov2_vits14` weights (Apache-2.0 License).

### Torsten Timm & Andreas Schinner — Self-Citation Text Generator Official Output (`data/external_benchmarks/timm_schinner_official_generated_text.txt`)
- **Source**: `https://github.com/TorstenTimm/SelfCitationTextgenerator` (`executable/generate/generated_text.txt`), accompanying Timm, T. & Schinner, A. (2020), *A possible generating algorithm of the Voynich manuscript*, *Cryptologia* 44(1), 1–19.
- **License**: MIT License. Used strictly as an unmodified external benchmark corpus in `exp182`.

### Antenore — `voynich-toolkit` & Vitaly Averyanov (2026) — `voynich.site`
- **Sources**: `https://github.com/antenore/voynich-toolkit` (MIT License) and Vitaly Averyanov (2026), Zenodo DOIs `10.5281/zenodo.21761191` & `10.5281/zenodo.21761982`. Referenced for independent cross-team hypothesis verification (gallows paragraph markers, unattributed Hand `?` Section C attribution, and zodiac 2-letter sigla hypothesis) in `exp182`.
