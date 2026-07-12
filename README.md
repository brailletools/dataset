# brailletools/dataset

Data assets for the [brailletools](https://github.com/brailletools) project.

## License

Original content in this repository (sample images, `.brf` test files, model weights, and any
scripts) is licensed under the [BSD-3-Clause license](LICENSE.md), consistent with the other
`brailletools` repositories.

The `data/angelina/` and `data/dsbi/` directories are git submodules pointing at third-party
upstream datasets that are **not covered by this repository's license** and do not declare an
explicit license of their own (no `LICENSE` file in either upstream repo, and GitHub reports no
detected license for either as of this writing). Both sets of authors ask only that their paper
be cited when their data is used — see the citations below. Anyone redistributing or building on
those submodules beyond citation should check with the upstream authors, since no explicit
redistribution terms are published by either project.

## Contents

### `data/sample-images/`
10 private phone photos of embossed Braille pages used for OCR pipeline development.
Collected by Jennifer Mankoff. All single-sided.

### `data/angelina/` *(git submodule)*
281 labeled Braille images from the Angelina Braille Reader project.

> Ovodov, Ilya G. "Optical Braille Recognition Using Object Detection Neural Network."
> ICCV 2021. https://github.com/IlyaOvodov/AngelinaDataset

Run `git submodule update --init data/angelina` to download.

Note: `books/` subset (212 images) is double-sided Braille — front side only is labeled.
`handwritten/` (28 images) and `uploaded/` (41 images, filtered) are single-sided.

License: none declared upstream (see [License](#license) above); citation required.

### `data/dsbi/` *(git submodule, optional)*
114 double-sided Braille images for out-of-distribution evaluation.

> Li, Renqiang, Hong Liu, Xiangdong Wan, and Yueliang Qiang. "DSBI: Double-Sided Braille Image
> Dataset and Algorithm Evaluation for Braille Dots Detection." arXiv:1811.10893 [cs.CV], 2018.
> https://github.com/yeluo1994/DSBI

Run `git submodule update --init data/dsbi` to download.

License: none declared upstream (see [License](#license) above); citation required. The DSBI
authors (Institute of Computing Technology, Chinese Academy of Sciences) can be reached at
lirenqiang@ict.ac.cn or hliu@ict.ac.cn for questions about the dataset.

### `brf/`
Sample `.brf` (Braille Ready Format) files for testing the braille2latex converter.

### `models/`
Trained model weights (tracked via Git LFS).

| File | Description |
|------|-------------|
| `cell_classifier.pt` | MobileNetV2 dot classifier trained on Angelina single-sided images |

## Downloading submodules

```bash
# All submodules at once
git submodule update --init --recursive

# Individual datasets
git submodule update --init data/angelina
git submodule update --init data/dsbi
```
