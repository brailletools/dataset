# brailletools/dataset

Data assets for the [brailletools](https://github.com/brailletools) project.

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

### `data/dsbi/` *(git submodule, optional)*
114 double-sided Braille images for out-of-distribution evaluation.

> Yeluo et al. DSBI: Double-Sided Braille Image Dataset.
> https://github.com/yeluo1994/DSBI

Run `git submodule update --init data/dsbi` to download.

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
