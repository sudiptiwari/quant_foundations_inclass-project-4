# Project 4 — Dimensionality Reduction & Classification on the AT&T faces

Quantitative Foundations · everything below is produced by `project4.ipynb` (see `README.md` to re-run). Figures are in `figures/`, every number in `results/results.json`.

---

## Summary

**Data.** 400 images = 40 people × 10 images, 112 × 92 pixels (10 304 numbers per image).

| Task | Main result |
|---|---|
| **1. Eigenfaces** (PCA on all 400 images) | Importance drops fast: eigenface 1 carries 17.6 % of the variance, the first 10 carry 60 %. **90 % of the variance needs 111 eigenfaces, 95 % needs 190.** |
| **2. Reconstruction** | About **50 eigenfaces give a clearly recognisable face** (14 % error); **about 100–120 give a "reasonable" one (≤ 10 % error)**; 260 give ≤ 5 %. For faces of people the PCA has never seen, the error levels off at about 14 % — the 10 % target is never reached. |
| **3. Face recognition** (face vs non-face), seed 0 | Method: distance from face space (C2), **k = 89, τ = 10.73**, both chosen from the 280 training faces only. All 120 test faces accepted (100 %); Fashion non-faces rejected 96.7 %; **MedNIST non-faces rejected only 65.0 %**. Overall accuracy 87.2 % (20-split mean 86.1 ± 1.2 %). |
| **4. Face identification**, seed 0 | LDA (C4), **k = 50**: **69 / 70 = 98.6 %** of the left-out images of the 35 known people named correctly (20-split mean 98.6 ± 1.3 %). Indicator regression (C3): 68/70 = 97.1 % (96.1 ± 2.2 %). |
| **Unknown people** (the 5 unseen subjects) | They cannot be named correctly, so I added an "unknown person" option: 98 % of them rejected on seed 0, but only **82 ± 13 %** over 20 splits — this part is noisy. |

**Three things to know before trusting these numbers**
1. **The face-vs-non-face result depends heavily on what the non-faces look like.** Clothes (Fashion-MNIST) are easy (AUC 0.995). Some medical scans (MedNIST AbdomenCT/ChestCT) are almost uniform grey images, and distance-from-face-space accepts them as faces (95–100 % of those two classes). I verified this directly: a completely blank image is accepted as a face (§3).
2. **The test set is small** (70 known + 50 unseen test faces, 5 unseen people), so one mistake moves identification accuracy by 1.4 points. That is why I also repeated everything for 20 random splits (§5).
3. **No test image was used to choose anything.** PCA, k, classifier and thresholds are all chosen on the 280 training faces. The PDF gives non-faces only as test data, so no non-face image is used for training or tuning either.

---

## 0. Exact set-up (to reproduce)

| Item | Value |
|---|---|
| Language / libraries | Python 3.12.3, numpy 2.5.5, matplotlib 3.11.2, Pillow 13.0.0 (`requirements.txt`) |
| Main seed | **0** (`SEED = 0` in the notebook). Random streams: `numpy.random.default_rng([seed, 0])` for the split, `[seed, 1]` for the non-face test images, `[seed, 2]` and `[seed, 3]` for cross-validation folds |
| Training set | 35 people × 8 images = **280 faces**. People (1-based): 1–8, 10–16, 18–31, 34–36, 38–40. Which 8 images of each person: `results/split_seed0.json` |
| Test: known people | the other **2 images of each of those 35 people = 70** |
| Test: unseen people | all 10 images of people **9, 17, 32, 33, 37 = 50** |
| Test: non-faces | **120 Fashion-MNIST** (test split, 28×28) + **120 MedNIST** (20 from each of 6 classes, 64×64); all converted to grey and stretched to 92×112. Test only. |
| Data checks (SHA-256) | `att_faces.zip` 509d763b…, Fashion `t10k-images-idx3-ubyte.gz` 346e55b9…, `MedNIST.tar.gz` f2f4881f… (full values in `code/prepare_data.py`) |
| Unzipping | `att_faces.zip` was extracted into its own new folder `data/att_faces/`, after checking that every entry name is `README` or `sN/M.pgm`. Images are read by a small strict PGM reader (size and value range checked); nothing from the archive is executed. |
| Pixel scale | all images are scaled to [0, 1] |

Lecture notation used (as in the notes): an image is a column `x` (p = 10 304); the data matrix `X` is p × n; PCA = SVD of the mean-centred `X`; eigenvalue λᵢ = σᵢ²/(n−1) — **C2, §1.4.2–1.4.5, eq. 1.26–1.30**.

I also checked my own code against the notes before using it (Part 0 of the notebook): the PCA columns are orthonormal; λᵢ = σᵢ²/(n−1) equals the eigenvalues of the covariance matrix; all components rebuild the data exactly; my regression equals `W = Y Zᵀ(Z Zᵀ)⁻¹` (**C3 eq. 2.3**); two-class LDA gives a straight-line boundary (**C4 eq. 2.9**). All checks pass.

---

## 1. Dimensionality reduction on all 400 images  *(lecture C2)*

**Idea in plain words.** A face image has 10 304 numbers, but faces look alike, so most numbers are redundant. PCA finds new "axes" ordered by how much of the picture-to-picture variation they explain. Each axis, viewed as an image, is an *eigenface*. Method (C2 §1.4.5): put one image in each column → subtract the mean face → SVD.

### 1.1 What the eigenfaces look like

![mean face and leading eigenfaces](figures/fig01_eigenfaces_leading.png)

* They are ghost-like, face-shaped patterns — not real faces. Eigenface 1 mainly captures overall brightness and the head outline (face against hair/background); the next few capture lighting direction and the contrast between hair/forehead and the lower face. Around eigenfaces 6–15 the patterns concentrate on the eyes and glasses, the mouth and the jaw line.
* A face is the *mean face plus a mix of eigenfaces*, so each eigenface is one "ingredient" (hence the project's phrase "standardised face ingredients").

![later eigenfaces](figures/fig02_eigenfaces_later.png)

* Later eigenfaces (#100 and beyond) are grainy noise: they carry tiny details and camera noise, not face structure.

### 1.2 How fast does the importance decrease?

![eigenvalues and cumulative variance](figures/fig03_importance.png)

| Goal | Eigenfaces needed |
|---|---|
| 50 % of the variance | k = 6 |
| 80 % | k = 44 |
| **90 %** | **k = 111** |
| 95 % | k = 190 |
| 99 % | k = 325 |

| k | λ_k / λ_1 | variance of eigenface k | cumulative |
|---|---|---|---|
| 1 | 1.0000 | 17.61 % | 17.6 % |
| 2 | 0.7329 | 12.91 % | 30.5 % |
| 5 | 0.2902 | 5.11 % | 48.0 % |
| 10 | 0.1024 | 1.80 % | 60.0 % |
| 20 | 0.0395 | 0.70 % | 70.0 % |
| 50 | 0.0136 | 0.24 % | 81.6 % |
| 100 | 0.0056 | 0.10 % | 89.1 % |
| 200 | 0.0024 | 0.04 % | 95.5 % |
| 399 | 0.0004 | 0.01 % | 100 % |

**Reading.** The importance falls very quickly at first (panel a: the first two eigenfaces alone carry 30 %), then slowly in a long tail (panel b: eigenvalues on a log scale fall roughly smoothly from 40 to 0.02). C2's "average eigenvalue" rule (keep components whose variance is above the average) gives **47** eigenfaces. Only 400 images exist, so there are at most 399 meaningful eigenfaces (the 400th has variance ≈ 1e-28 = 0, as it must be after subtracting the mean).

### 1.3 Face reconstruction

A face is rebuilt from k eigenfaces as **x̂ = mean + Σᵢ₌₁ᵏ (pᵢᵀ(x − mean)) pᵢ** (C2 §1.4.5). I measure the **relative error ‖x − x̂‖ / ‖x‖** (0 % = perfect). *Before looking at results* I fixed my own definition of "reasonable": mean relative error ≤ 10 % (and ≤ 5 % as "good"), and the person should still be recognisable.

Six images of six different people (seed 0 picks persons 2, 11, 13, 19, 23, 30; one random image each), PCA on all 400 images, as the project asks:

![reconstruction of six faces](figures/fig04_reconstruction.png)

**(a) What changes as k grows.** k = 0 is just the mean face (a blur). k = 1–5: a blurry "average person" with the right overall brightness and head shape. k = 10–20: eyes, glasses and hair line appear, but individual identity is still vague. **k = 50: the person is clearly recognisable** (e.g. the glasses and beard of the first and second row). k = 100–200: only fine skin/hair detail is missing. k = 399: perfect.

![error curve](figures/fig05_reconstruction_error.png)

| k | mean rel. error, all 400 images (in-sample) | mean rel. error, 120 images the PCA never saw |
|---|---|---|
| 0 | 32.3 % | 32.7 % |
| 1 | 29.1 % | 29.5 % |
| 5 | 23.2 % | 24.3 % |
| 10 | 20.5 % | 21.9 % |
| 20 | 17.7 % | 19.8 % |
| 50 | 13.9 % | 17.4 % |
| 100 | 10.7 % | 15.9 % |
| 200 | 6.9 % | 14.7 % |
| 279 | 4.4 % | 14.2 % |

**(b) How many eigenfaces are enough?**

| Criterion | PCA on all 400 (the project's setting) | faces PCA has not seen |
|---|---|---|
| mean error ≤ 10 % | **k = 117** | never reached (14.2 % at k = 279) |
| mean error ≤ 5 % | k = 260 | never reached |
| 90 % of images have error ≤ 10 % | k = 160 | never reached (18.2 %) |

**Answer:** with the project's setting, **≈ 50 eigenfaces already give a recognisable face (14 % error) and ≈ 100–120 give a reasonable reconstruction (≤ 10 %)** — i.e. about 1 % of the 10 304 pixel numbers. Beyond that you buy only fine detail.
**Important caution:** in-sample the error goes to exactly 0 at k = 399 only because the 400 images are what the eigenfaces were built from. To see the honest picture I also fitted PCA on the 280 training images and rebuilt 120 images it had never seen (orange curve, and the figure below): the error plateaus at about 14 %. Eigenfaces describe the *general* structure of faces well, but the personal details of a new person (exact eye shape, moles, glasses) are not in them.

![reconstruction of unseen people](figures/fig06_reconstruction_unseen.png)

---

## 2. Classification set-up

From here on **PCA is fitted on the 280 training faces only** (never on test images). Split and sets are in §0. The non-face examples:

![faces and non-faces](figures/fig07_faces_vs_nonfaces.png)

**How I choose every number (rule: training faces only).** Cross-validation (CV) inside the 280 training faces. Two splits of CV are used, because the two tasks need different things:
* *Recognition* must cope with **new people**, so CV folds hold out **whole people** (5 folds × 7 people), and PCA is refitted on the other people each time.
* *Identification* is tested on **new images of known people**, so CV folds hold out 2 of each person's 8 images (4 folds).

---

## 3. Face recognition — is it a face?  *(lecture C2: PCA reconstruction)*

**Method: distance from face space (DFFS).** Project the image on the first k eigenfaces and rebuild it. A real face is rebuilt well; a non-face (clothes, a body scan) is not, because it is not made of "face ingredients". The leftover **DFFS = ‖(x − mean) − P_k P_kᵀ(x − mean)‖** is the score; the rule is **"face if DFFS ≤ τ"**.
I chose this method because it learns from *faces only* — which is exactly what the project provides for training. The classifiers of C3/C4 (regression, LDA) need examples of both classes, and the project gives non-faces only as test images, so I use C3/C4 for identification (§4) instead.

**Choosing k.** *k = 89 = the number of eigenfaces explaining 90 % of the variance of the 280 training faces* — one of the standard criteria listed in C2 §1.4.5. I checked what more eigenfaces would buy with the person-held-out CV (panel b): the error on new people goes from 17.8 % at k = 89 to 16.9 % at k = 150 — only 0.9 points for 60 extra eigenfaces, so the rule is not wasteful (there is no sharp "elbow"; the error just keeps falling slowly).

**Choosing τ.** *τ = the 95th percentile of DFFS of faces of people the model has not seen* (from the same 5-fold person-held-out CV) = **10.73**. The idea: new faces have a larger DFFS than training faces (the model never saw them), so τ must be set on held-out people, otherwise it is too tight. At 95 % I expect to wrongly reject about 5 % of new faces. **This 95 % is my own choice of a standard trade-off.** Without non-face training data there is no honest way to tune it further, and I do not tune on the test set.

![choosing k](figures/fig08_recognition_choose_k.png)

### Results (seed 0, k = 89, τ = 10.73)

| Test images | number | called "face" | correct |
|---|---|---|---|
| faces of known people | 70 | 100.0 % | 100.0 % |
| faces of unseen people | 50 | 100.0 % | 100.0 % |
| non-faces: Fashion | 120 | 3.3 % | 96.7 % |
| non-faces: MedNIST | 120 | 35.0 % | **65.0 %** |

Overall accuracy 87.2 % (360 images); balanced accuracy 0.904; ROC area: vs Fashion **0.998**, vs MedNIST **0.733**.

![ROC curves](figures/fig09_recognition_roc.png)
![score distribution](figures/fig10_recognition_scores.png)

**Reading.**
* **Faces are accepted, including new people:** all 120 test faces were accepted (the ~5 % expected rejection did not show up on seed 0; over 20 splits it is 0.6 % of known and 2.9 % of unseen-people faces rejected).
* **Fashion items are rejected (96.7 %)**: clothes have shapes and edges the face ingredients cannot rebuild.
* **MedNIST is the weak spot: 35 % are wrongly accepted.** The breakdown by class explains why:

| MedNIST class | wrongly accepted | median DFFS | mean pixel (0–1) | contrast (pixel std) |
|---|---|---|---|---|
| AbdomenCT | **95 %** | 7.0 | 0.44 | 0.095 |
| ChestCT | **100 %** | 5.0 | 0.51 | 0.044 |
| BreastMRI | 5 % | 13.4 | 0.09 | 0.185 |
| CXR (chest X-ray) | 5 % | 14.2 | 0.55 | 0.288 |
| Hand | 0 % | 19.2 | 0.24 | 0.307 |
| HeadCT | 5 % | 15.8 | 0.23 | 0.241 |
| *faces (for comparison)* | *100 %* | *7.6* | *0.44* | *0.185* |

  AbdomenCT and ChestCT images are **nearly uniform grey** (contrast 0.04–0.10 against 0.19 for faces) with a mean brightness close to the average face. The eigenfaces contain smooth brightness patterns (faces differ a lot in lighting), so an almost featureless image is "explained" almost as well as a face. I tested this directly with seed-0 eigenfaces (k = 89, τ = 10.73): **a completely blank image is accepted as a face** (DFFS 7.68 for black, 6.22 for dark, 3.26 for mid-grey, 8.56 for bright). This is a known weakness of the distance-from-face-space idea, not a bug.
* Seen from the diagnostic panel (right): the AUC against MedNIST is only 0.70–0.83 for every k I tried (best 0.83 at k = 2), so no choice of k would have fixed it. I did **not** use this panel to choose k (it uses test images); it only shows the problem is not the k.

**Over 20 random splits** (mean ± std): known faces accepted 99.4 ± 0.9 %, unseen-people faces 97.1 ± 4.3 %, Fashion rejected 95.2 ± 1.8 %, MedNIST rejected 64.5 ± 1.4 %; overall accuracy 86.1 ± 1.2 %; AUC vs Fashion 0.995, vs MedNIST 0.726. The chosen k is 88–94 (median 90) and τ = 10.73 ± 0.10, so the choices are stable.

---

## 4. Face identification — who is it?  *(lectures C3 and C4)*

Two classifiers from the lectures, working on the k eigenface coefficients (PCA fitted on the 280 training faces):

* **Indicator-response linear regression (C3 §2.1.1):** the response of each image is a 35-long 0/1 vector (a 1 at its person); `W = Y Zᵀ(Z Zᵀ)⁻¹` (eq. 2.3, with an extra constant term); the predicted person is the largest entry of `W z`.
* **Linear discriminant analysis, LDA (C4 §2.1.2):** each person is a Gaussian with its own mean μₖ and a covariance Σ shared by all people (Σ estimated with divisor N − K), priors πₖ = Nₖ/N; predict the person with the largest `δₖ(x) = xᵀΣ⁻¹μₖ − ½μₖᵀΣ⁻¹μₖ + log πₖ` (eq. 2.10–2.11).

**Choosing k and the classifier** by 4-fold CV on the training images (each fold holds out 2 of each person's 8 images; PCA refitted every time):

![identification CV](figures/fig11_identification_cv.png)

| Classifier | chosen k | CV accuracy |
|---|---|---|
| Indicator regression (C3) | 60 | 95.0 % |
| **LDA (C4)** | **50** | **97.1 %** |

LDA wins on CV (and was chosen in 19 of 20 splits). Plain-language reading of the curves: with very few eigenfaces (k < 15) there is not enough information to tell 35 people apart; accuracy rises quickly and plateaus around k = 30–80. **LDA collapses for large k** (87 % at k = 170): its pooled covariance matrix Σ is estimated from only N − K = 175 degrees of freedom in a CV fold, so with k close to that number it is nearly singular and unreliable. Regression has no covariance to estimate and degrades more slowly. This is a good example of why k must be chosen by experiment.

### Test results — the 70 left-out images of the 35 training people (seed 0)

| Classifier | k | correct | accuracy |
|---|---|---|---|
| Indicator regression (C3) | 60 | 68 / 70 | 97.1 % |
| **LDA (C4)** | **50** | **69 / 70** | **98.6 %** |

The one LDA mistake is test image number 49 of person 5, named as person 40:

![mistake](figures/fig12_identification_errors.png)

### The 5 unseen people (and "unknown person")

Their 50 images belong to nobody in the training set, so **no name can be right**; a plain classifier would still name someone. I added a reject option: each classifier gives an "unknown-ness" score (LDA: smallest Mahalanobis distance to a person's mean; regression: minus its largest output), and an image is called **"unknown person"** if the score exceeds τ_id. τ_id is chosen inside the training set by *pretending 5 of the 35 training people are strangers* (10 repeats; train on the other 30 people × 6 images) and maximising the average of "known images accepted **and** named correctly" and "strangers rejected":

![choosing tau_id](figures/fig13_openset_threshold.png)

| Classifier | τ_id | known: accepted AND correct (70) | known: wrongly rejected | unseen people rejected (50) |
|---|---|---|---|---|
| Indicator regression | −0.387 | 90.0 % | 10.0 % | 98.0 % |
| LDA | 98.1 | 91.4 % | 7.1 % | 98.0 % |

The plot shows the unavoidable trade-off: a strict τ_id rejects strangers but also rejects real known faces; a loose one does the opposite.

### The complete system (seed 0)

Recognition by DFFS (k = 89, τ = 10.73), then identification by LDA (k = 50, τ_id = 98.1):

| Test images | called "face" | outcome |
|---|---|---|
| known people (70) | 100 % | **named correctly 91.4 %** |
| unseen people (50) | 100 % | labelled "unknown" 98.0 %, wrongly given a name 2.0 % |
| Fashion non-faces (120) | 3.3 % | rejected overall (not a face, or unknown) 100 % |
| MedNIST non-faces (120) | 35.0 % | rejected overall 95.0 % |

Note how the two stages help each other: the 35 % of MedNIST images that pass the face check are mostly rejected a second time because they are far from every known person.

---

## 5. How much can I trust one split? — 20 random splits

The whole pipeline — which 35 people, which 8 images, which non-face test images, the CV folds, k, and all thresholds — was repeated for seeds 0–19 (seed 0 = the main experiment). Mean ± standard deviation:

![20 splits](figures/fig14_multiseed.png)

| Identification | chosen k (median, range) | accuracy on the 70 known images | known: accepted AND correct | unseen people rejected |
|---|---|---|---|---|
| Indicator regression (C3) | 80 (60–150) | 96.1 ± 2.2 % | 80.9 ± 6.1 % | 95.3 ± 4.4 % |
| **LDA (C4)** | 45 (30–60) | **98.6 ± 1.3 %** | 89.8 ± 4.3 % | 82.4 ± 13.0 % |

* **LDA is better at naming known people** on average (98.6 vs 96.1 %), consistent with the CV choice. A plausible reason (not tested separately): LDA uses the covariance to give less weight to noisy eigenface directions, while regression weights them all alike.
* **The "unknown person" part is the least reliable result.** Regression rejects more strangers (95 %) but also accepts fewer known faces correctly (81 %); LDA is the opposite (90 % / 82 %). The spread for LDA (± 13 points) is large because the 5 unseen people are only 5 examples of "a stranger": on some splits they look like somebody in the training set, on others they do not.
* **Complete system, 20 splits:** known images named correctly 89.2 ± 5.0 %; unseen people labelled "unknown" 83.4 ± 13.4 %; Fashion non-faces rejected 99.8 ± 0.9 %; MedNIST non-faces rejected 96.9 ± 3.5 %.

---

## 6. Limitations and honest notes

* **Non-faces are a choice I had to make.** The dataset has none, so I used Fashion-MNIST (clothes) and MedNIST (medical scans). The conclusion "DFFS rejects 65 % of MedNIST" is about *this* non-face set; with, say, random photographs of objects the numbers would differ. The two sets are deliberately different (easy vs hard).
* **Face recognition by DFFS is not good enough for nearly uniform images** (blank image → accepted as a face). A fix would be to normalise images for brightness/contrast first, or to train a two-class model on non-face images (C3/C4). I did **not** do this: the project gives no non-face training images and asks for the simple method. I report the weakness instead of hiding it.
* **τ for recognition (95th percentile) is a conventional choice**, not an optimised one, because optimising needs non-face examples.
* **k = 89 vs 111:** Part 1 uses all 400 images (the project asks for that) where 90 % needs 111 eigenfaces; the classification uses only the 280 training faces, where 90 % needs 89 (fewer images → fewer directions).
* **Small test set.** Seed 0 gives a single, plausible but not guaranteed typical outcome; the 20-split table is the better guide.
* **PCA is linear and uses pixels directly**, so it is sensitive to lighting, pose and position; the AT&T images are well aligned, which is why it works so well here.

---

## 7. Where each method comes from

| Method | Lecture | Where used |
|---|---|---|
| Mean-centring, covariance (1/(n−1))XXᵀ, SVD, eigenfaces, variance-explained rules | **C2** §1.4.2–1.4.5, eq. 1.26–1.30 | §1, §3, §4 (features) |
| Reconstruction from k components | **C2** §1.4.5 | §1.3, §3 (DFFS) |
| Indicator-response linear regression `W = YZᵀ(ZZᵀ)⁻¹` | **C3** §2.1.1, eq. 2.3–2.5 | §4 |
| LDA, `δₖ(x)`, pooled covariance, priors | **C4** §2.1.2, eq. 2.6–2.11 | §4 |
| Cross-validation, thresholds, "unknown person" rule | my own design (not from the lectures) | §3, §4 |
