# ForensicsApp

ForensicsApp is our semester project for the MSc Computer Vision course.  
It is a Tkinter desktop app: every lab exercise is a tool in the sidebar, grouped  
by set ("Set N · Topic"). The tools work on the image open in the app, and the  
result can be undone, reset or exported.

The app shell (image view, undo/redo/reset, open/export, tool registry) comes  
from the course starter; the tools in `forensics_app/tools/setN/` are ours.

## Quick start

Python 3.10 or newer is recommended.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py
```

On some Linux distributions, Tkinter is a separate system package. For example,  
Ubuntu/Debian users may first need `sudo apt install python3-tk`.

The course handout for the app shell is [docs/STUDENT_GUIDE.md](docs/STUDENT_GUIDE.md).

## Implemented features

### Set 1 · Basics (examples from the starter)

| Tool | What it does |
| --- | --- |
| Inspect image | Shows size, mode and other basic properties without changing the image. |
| Convert to grayscale | Converts the image to 8-bit grayscale. |

### Set 2 · Image Processing

| Exercise | Tool | What it does |
| --- | --- | --- |
| 2.1 | Channel split | Splits a colour image into its red, green and blue channels. |
| 2.2 | Channel swap | Swaps the red and green channels.<br>**(⚠ Known issue: the two channels cannot be chosen, and a grayscale image makes the tool crash.)** |
| 2.3 | Masking | Keeps the pixels brighter than a threshold (135).<br>**(⚠ Known issue: the threshold is fixed; the image is not converted to grayscale, so R, G and B are masked separately; the binary mask and the inverse masked image are not shown.)** |
| 2 | Virtual try-on | Not in this version.<br>**(⚠ Known issue: missing.)** |
| 2.4 | Histogram | Grayscale or RGB histograms in a separate window; the image is not changed. |
| 2.5 | Contrast stretching | Stretches the range between two percentiles to 0–255 (same percentiles for R, G and B). |

### Set 3 · Filtering & Edges

| Exercise | Tool | What it does |
| --- | --- | --- |
| 3.1 | Convolution | Convolves the image with a kernel typed in a grid (any size up to 15×15, with a divisor). |
| 3.2 | Image filters | Gaussian, median, Sobel, Prewitt, Scharr, unsharp mask and Otsu threshold from `skimage.filters`. |
| 3.3 | Canny edge detection | Canny with configurable sigma and optional low/high thresholds. |
| 3.4 | Edge visualization | Draws the Canny edges on top of the original image. |
| 3.5 | Image sharpening | Sharpening by unsharp masking. |

### Set 4 · Template Matching & HOG

| Exercise | Tool | What it does |
| --- | --- | --- |
| 4.1 | Normalized cross-correlation | Choose an image and a template; shows the correlation map and the pixels above a threshold.<br>**(⚠ Known issue: does not use the image open in the app; the image is chosen again inside the tool.)** |
| 4.2 | Template Matching Configs | Template matching with a rotation angle and a threshold; matches are circled on the image.<br>**(⚠ Known issue: also draws Canny edges on the result (extra "Canny Sigma" setting), which the exercise does not ask for; it does not change the matches. Does not use the image open in the app.)** |
| 4.3 | HOG features | Extracts HOG features and shows the oriented-gradient image. |
| 4.4 | Person detection (HOG) | Sliding window over the image; finds the window most similar to a person template using HOG. |

### Set 5 · SIFT

| Exercise | Tool | What it does |
| --- | --- | --- |
| 5.1 | Corner detection | FAST or Harris corners with a configurable peak threshold, marked in red. |
| 5.2 | Keypoints (ORB, SIFT) | Extracts ORB or SIFT keypoints and descriptors and draws them. |
| 5.3 | Match with second image | Matches the keypoints of the image with a second image. |
| 5.4 | Closest image in folder | Finds the image in a folder that best matches the current one. Ranked by RANSAC inliers; can be switched to the simple "most matches" rule from the slide. |

### Set 6 · Faces

| Exercise | Tool | What it does |
| --- | --- | --- |
| 6.1 | Face Detection (YuNet) | Detects faces with the YuNet network (box, 5 landmarks, confidence), on the open image or live from the webcam (press Q to stop). |
| 6.2 | Eigenfaces (PCA) | Downloads LFW, splits it into train/test, fits PCA on the train faces and shows the mean face and the first K eigenfaces.<br>**(⚠ Known issue: retrains and rewrites every face PNG on each run; the first run downloads about 200 MB.)** |
| 6.3 | Face Recognition (Eigenfaces) | Picks a test face, projects it with the 6.2 model and shows the 3 nearest train faces with their PCA distance.<br>**(⚠ Known issue: only faces from the LFW test split can be chosen; a newly opened photo cannot be recognized.)** |

### Set 7 · Bag of Visual Words

| Exercise | Tool | What it does |
| --- | --- | --- |
| 7.1 | Codebook (visual words) | Extracts ORB/SIFT descriptors from a dataset, splits train/test, clusters with K-Means (K = 10 × classes), trains an SVM and shows the visual words. |
| 7.2 | Histogram of visual words | Shows the word histogram of one random test image of each class. |
| 7.3 | Classify image | Builds the histogram of the open image and classifies it with the 7.1 SVM. |

### Set 8 · CNN

| Exercise | Tool | What it does |
| --- | --- | --- |
| 8.1 | (notebook, not in the app) | Trains the CNNs on CIFAR-10 in Colab: a small CNN and InceptionV3 (transfer learning). Exports each one as `.onnx` with a `.json` model passport, and saves the small CNN's features of the test images. |
| 8.2 | Classify image (CNN) | Loads a trained model and its passport, prepares the open image as the passport says and shows the probability of each of the 10 classes and the training history. Runs the `.onnx` file with onnxruntime (no TensorFlow in the app). |
| 8.3 | Feature projection (t-SNE, UMAP) | Choose whose features (small CNN, 128 values, or InceptionV3, 1024 values) and projects the features of the CIFAR-10 test images onto 2D with t-SNE and UMAP, one color per class. |

### Set 9 · Object Detection

| Exercise | Tool | What it does |
| --- | --- | --- |
| 9.1 | Pretrained YOLO Detection | Finds everyday objects (the 80 COCO classes) in the open image with pretrained YOLO11n. |
| 9.2 | (notebook, not in the app) | Trains a YOLO model on the blood cell dataset in Colab and saves it as `models/set9/colab/blood_cell_best.pt`. |
| 9.3 | Blood Cell Detection (GT vs Pred) | Loads the trained blood cell model, detects the cells in an unseen test image and draws the ground-truth boxes (from the YOLO `.txt` label file) next to the predicted boxes. |
| 9.3 | Blood Cell Investigation Studio | Runs the blood cell model with a review window: inspect and correct the detections, compare preprocessing, export a report. |

### Set 10 · Vision Foundation Models

| Exercise | Tool | What it does |
| --- | --- | --- |
| 10.1 | CLIP Zero-Shot Classification | Classifies the open image with pretrained CLIP into classes typed by the user (or a preset), using a text template such as "a photo of a {}.", and shows the probability of each class. |

### Set 11 · Segmentation

| Exercise | Tool | What it does |
| --- | --- | --- |
| 11.1 | (notebook, not in the app) | Trains two U-Nets on TrayDataset in Colab: binary (food / not food, BCE + Dice loss) and multi-class (43 classes, cross-entropy). Saves each one as `.pt` (weights) with a `.json` model passport in `models/set11/colab/`. |
| 11.1 | Segment image (U-Net) | Loads a U-Net trained in the Set 11 notebook (binary food / not food, or 43 classes, on TrayDataset) and segments the open image: shows the original image, the segmentation mask and the overlay in a 2x2 grid. For TrayDataset images (`XTest` / `XTrain`) it also shows the true mask (`yTest` / `yTrain`) and the Dice score. |

## Models and data

Datasets and most trained models are not committed (see `.gitignore`).
Models are kept in one folder per set: `models/set6/`, `models/set7/`, `models/set8/colab/`, `models/set9/`, `models/set10/`, `models/set11/colab/`.

| Used by | File or folder | Where it comes from |
| --- | --- | --- |
| 6.1 | `models/set6/face_detection_yunet_2023mar.onnx` | Committed (pretrained, from OpenCV Zoo). Downloaded again if missing. |
| 6.2 | `images/set6-images/` | Created by 6.2: LFW download (`lfw_home/`) and the train/test face PNGs. |
| 6.2, 6.3 | `models/set6/eigenfaces_pca.npz` | Created by 6.2 (PCA model); 6.3 loads it. |
| 7.1–7.3 | `images/set7-images/<class>/` | The dataset: one subfolder per class (we used butterfly, dalmatian and kangaroo). 7.1 also writes `train/` and `test/` here. |
| 7.2, 7.3 | `models/set7/bow_model.npz`, `models/set7/bow_classifier.pkl` | Created by 7.1. |
| 8.2 | `models/set8/colab/set8_small_cnn.onnx` + `.json` | Committed (trained in the 8.1 notebook, about 4 MB; Colab run of 2026-11-22 (evening), test accuracy 67.2%). |
| 8.2 | `models/set8/colab/set8_inception.onnx` + `.json` | From the 8.1 notebook (test accuracy 78.9%); not committed (about 96 MB). The tool lists it only if the files are there. |
| 8.2 | `images/set8-images/` | Committed (about 400 KB). Test images: 10 per class from the CIFAR-10 test set, named `<class>_<number>.png`. |
| 8.3 | `models/set8/colab/set8_test_features.npz` | Committed (small CNN features of the 10000 test images, 128 values each, from the 8.1 notebook). |
| 8.3 | `models/set8/colab/set8_test_features_inception.npz` | InceptionV3 features of the 10000 test images (1024 values each, the layer before its classifier); not committed (about 41 MB). The tool lists it only if the file is there. |
| 8.2, 8.3 | `models/set8/colab/set8_shallow_cnn.*`, `set8_vgg.*`, `set8_test_features_shallow_cnn.npz`, `set8_test_features_vgg.npz` | From the 8.1 notebook; not committed. The tools list them only if the files are there. |
| 9 | `models/set9/yolo11n.pt` | Committed (pretrained YOLO11n from Ultralytics). |
| 9 | `models/set9/colab/blood_cell_best.pt` | Committed (blood cell model trained in Colab, about 5.5 MB). |
| 10.1 | `models/set10/clip/` | Pretrained CLIP (`openai/clip-vit-base-patch32`, Hugging Face), downloaded on the first run (about 600 MB); not committed. |
| 11.1 | `models/set11/colab/set11_unet_binary.pt` + `.json`, `set11_unet_multiclass.pt` + `.json` | Committed (U-Nets trained in the Set 11 notebook in Colab, about 2 MB each; `.json` = model passport). A model trained locally can be put in `models/set11/local/`; the tool lists it only if the files are there. |
| 11.1 | `images/set11-images/TrayDataset/` | TrayDataset (from the lab materials): `XTrain` / `XTest` images, `yTrain` / `yTest` true masks (class number per pixel), `classes.csv`. Not committed. |

## Project layout

```
run.py                      start the app
forensics_app/
  app.py, ui/, core/        app shell from the starter
  tools/
    __init__.py             registers every tool in the sidebar
    base.py, registry.py    tool contract
    common.py               helpers shared by all sets
    set1/ … set11/          one folder per lab set
models/setN/                pretrained / trained models, one folder per set
docs/STUDENT_GUIDE.md       starter handout
```

## Useful commands

```
python -m forensics_app
python -m compileall forensics_app
```
