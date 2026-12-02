# brailletools/dataset

Data assets for the [brailletools](https://github.com/brailletools) project.

## License

Original content in this repository (sample images, `.brf` test files, model weights, and any scripts) is licensed under the [BSD-3-Clause license](LICENSE.md), consistent with the other `brailletools` repositories.

The `data/angelina/` and `data/dsbi/` directories are git submodules pointing at third-party upstream datasets that are **not covered by this repository's license** and do not declare an explicit license of their own (no `LICENSE` file in either upstream repo, and GitHub reports no detected license for either as of this writing). Both sets of authors ask only that their paper be cited when their data is used — see the citations below. Anyone redistributing or building on those submodules beyond citation should check with the upstream authors, since no explicit redistribution terms are published by either project.

## Contents

### `data/sample-images/`

10 private phone photos of embossed Braille pages used for OCR pipeline development. Collected by Jennifer Mankoff. All single-sided.

### `data/angelina/` _(git submodule)_

281 labeled Braille images from the Angelina Braille Reader project.

> Ovodov, Ilya G. "Optical Braille Recognition Using Object Detection Neural Network."
> ICCV 2021. https://github.com/IlyaOvodov/AngelinaDataset

Run `git submodule update --init data/angelina` to download.

Note: `books/` subset (212 images) is double-sided Braille — front side only is labeled.
`handwritten/` (28 images) and `uploaded/` (41 images, filtered) are single-sided.

License: none declared upstream (see [License](#license) above); citation required.

### `data/dsbi/` _(git submodule, optional)_

114 double-sided Braille images for out-of-distribution evaluation.

> Li, Renqiang, Hong Liu, Xiangdong Wan, and Yueliang Qiang. "DSBI: Double-Sided Braille Image
> Dataset and Algorithm Evaluation for Braille Dots Detection." arXiv:1811.10893 [cs.CV], 2018.
> https://github.com/yeluo1994/DSBI

Run `git submodule update --init data/dsbi` to download.

License: none declared upstream (see [License](#license) above); citation required. The DSBI authors (Institute of Computing Technology, Chinese Academy of Sciences) can be reached at lirenqiang@ict.ac.cn or hliu@ict.ac.cn for questions about the dataset.

### `data/braille_natural/` _(not tracked — fetch manually, see below)_

212 real-world "natural scene" photos of Braille (embossed signage, elevator buttons, etc.), as opposed to `angelina`/`dsbi`'s flat page scans/photos. Localization-only: every box is labeled with a single generic class, no dot-pattern info — useful for detector training, not for the cell classifier.

Sourced from the training data recipe of
[snoop2head/DotNeuralNet](https://github.com/snoop2head/DotNeuralNet) (the model behind
[snoop2head/yolov8m-braille](https://huggingface.co/snoop2head/yolov8m-braille) on HuggingFace), which combines this with `angelina`/`dsbi`/a Kaggle set to train its detector. DotNeuralNet's own README points to a Baidu Netdisk share
(`https://pan.baidu.com/s/10WqYvC3BDltl6cTTwtUEmQ?pwd=499i`) with no stated uploader or license — treat it the same as `angelina`/`dsbi` above (no redistribution terms published, so we don't vendor it into this repo; fetch it yourself from that link if you need it).

As originally distributed, this data ships as three exports of the _same_ 164 train + 48 test images in different annotation formats (`VOC_Braille` XML, `Org` labelme JSON, `ICDAR_Braille` quad-point txt) — verified by identical filename sets across all three. We kept only `VOC_Braille` (Pascal VOC XML) and deleted the other two as pure redundancy (~270MB saved).

License: none declared upstream (see [License](#license) above); not redistributed here.

### `brf/`

Sample `.brf` (Braille Ready Format) files for testing the braille2latex converter.

### `models/`

Trained model weights.

| File                          | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `cell_classifier.pt`, `.onnx` | MobileNetV2 six-dot classifier. A release model (see below), trained 2026-11-29 on Angelina and DSBI, front and back sides, with narrow cell boxes.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `cell_detector.pt`, `.onnx`   | YOLOv8n single-class cell detector, a release model (see below) trained 2026-11-29 on `angelina`, `dsbi`, `braille_natural` and images without Braille, with narrow cell boxes (width about 0.54 of the cell pitch), tiled so a box is 30 px wide. `TARGET_CELL_PX` and the box shape in `brailleocr/dot_pattern_utils.py` must match. It finds the raised dots of the side facing the camera, lit from the top of the page: on DSBI it learned only the front-side labels, so dents from the other side are background. `readPage` in `brailleocr` reads light from the bottom, or the other side, by inverting or mirroring the image. |

**Release models.** These weights also train on test sets that had already been looked at: the
Angelina uploads, the DSBI test split, and the `braille_natural` test split without 9 images that
are not photos of embossed Braille. Their scores on those sets are not test results. Development
pages are used to choose between models and are not trained on. Held-out pages are neither
trained on nor used to choose.

The training code is in `brailletools/braille-training`. The `.onnx` files are what the web
editor runs; the detector's embedded metadata identifies Ultralytics, which is licensed under the AGPL-3.0.

#### Publishing the weights

`scripts/publish_models.py` makes the files in `models/` from the local training outputs. The
detector's training outputs record local paths, so the script:

- in `cell_detector.pt`, sets the `git` record to `None` and makes the `data`, `project` and
  `save_dir` training arguments relative;
- in `cell_detector.onnx`, replaces the `description` metadata field;
- copies both classifier files unchanged.

It stops with an error if an output still holds a local path or user name, or if a tensor or
initializer changed. With `--published-dir`, it also checks the files in that folder. It needs
torch, ultralytics and onnx, which the `export` environment of a sibling `braille-training`
checkout provides. Loading a `.pt` file can run code, so only use files you produced yourself.

```bash
../braille-training/.pixi/envs/export/bin/python scripts/publish_models.py \
    --run-dir ../retrain/box-shape --arm release \
    --description "Braille cell detector (YOLOv8n), front side, narrow boxes, release model trained 2026-11-29" \
    --out-dir "$TMPDIR/publish" --published-dir models
```

To publish new weights, run it without `--published-dir`, copy the four model files from the
`--out-dir` folder to `models/`, run it again with `--published-dir models`, and replace the
table below with the `sha256.md` it writes.

SHA-256 of the current release, as local training output and as published here:

| File                   | Local SHA-256                                                      | Published SHA-256                                                  |
| ---------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `cell_detector.pt`     | `87b7f4ea6320e41cc5aa0ca00e48f98e926fabd647360cc7bea5d392756930f0` | `820dec6e49c18d111cf183014777b6056b9831fac00ac51454a01e33e4f48d39` |
| `cell_detector.onnx`   | `a2e114596323f3253faa2876193fc6f3600aa498335b31d4aa73f70aeaa50a2d` | `deffdd1eeb3f109056b3af876313eed2b6c0f0ddcb8cc90dfcb9effe7a856ca0` |
| `cell_classifier.pt`   | `6252ac5adf3f18a3eb0891419dd0abbf83b2a7c839c41fdea4b69121de6cbb9f` | `6252ac5adf3f18a3eb0891419dd0abbf83b2a7c839c41fdea4b69121de6cbb9f` |
| `cell_classifier.onnx` | `78ce6e51d4957b8e0916f03c71360dec7bd92418a76e599633aa233b13a20f08` | `78ce6e51d4957b8e0916f03c71360dec7bd92418a76e599633aa233b13a20f08` |

## Downloading submodules

```bash
# All submodules at once
git submodule update --init --recursive

# Individual datasets
git submodule update --init data/angelina
git submodule update --init data/dsbi
```
