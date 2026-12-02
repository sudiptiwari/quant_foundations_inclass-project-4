"""
p4lib.py - all the "real" code for Project 4 (PCA eigenfaces + linear classifiers).

Notation follows the lecture notes (C1-C4):
  * Data matrix X is p x n: every COLUMN is one image (p = 112*92 = 10304 pixels).   [C2, sec 1.4.2]
  * PCA:   Xc = X - mean ;  Xc = U S V^T (SVD) ;  principal components = columns of U ;
           variance along component i = lambda_i = s_i^2 / (n-1).                       [C2, eq 1.27-1.30]
  * Indicator-response linear regression:  W = Y Z^T (Z Z^T)^-1 ,  class = argmax(W z)  [C3, eq 2.3-2.5]
  * LDA: discriminant  delta_k(x) = x^T S^-1 mu_k - 1/2 mu_k^T S^-1 mu_k + log pi_k ,
         S = pooled covariance with divisor (N-K) ,  class = argmax_k delta_k(x)        [C4, eq 2.6-2.11]

Everything that touches downloaded / untrusted data is parsed by small, strict readers below
(no pickle, no eval, no executing anything that comes from the archives).
"""
import gzip
import io
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

H, W = 112, 92            # AT&T face size (rows, cols)
P = H * W                 # 10304 pixels
N_SUBJ, N_IMG = 40, 10


# ----------------------------------------------------------------------------------------------
# 1.  Data loading (strict, no code execution)
# ----------------------------------------------------------------------------------------------
def extract_faces_zip(zip_path, dest):
    """Extract att_faces.zip into the (empty) folder `dest`, after checking every entry name."""
    dest = Path(dest)
    ok = re.compile(r"^(README|s(\d{1,2})/(\d{1,2})\.pgm|s\d{1,2}/)$")
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        bad = [n for n in names if not ok.match(n)]
        if bad:
            raise ValueError(f"unexpected entries in zip: {bad[:5]}")
        if any(dest.iterdir()):
            return  # already extracted, do not touch
        for n in names:
            if n.endswith("/"):
                (dest / n).mkdir(parents=True, exist_ok=True)
            else:
                target = (dest / n).resolve()
                assert dest.resolve() in target.parents or target.parent == dest.resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(n))


def read_pgm(path):
    """Minimal strict reader for binary PGM (P5), 8-bit, 92 x 112."""
    b = Path(path).read_bytes()
    m = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", b)
    if not m:
        raise ValueError(f"{path}: not a P5 pgm")
    w, h, mx = map(int, m.groups())
    if (w, h, mx) != (W, H, 255):
        raise ValueError(f"{path}: unexpected size/maxval {(w, h, mx)}")
    data = b[m.end():]
    if len(data) != w * h:
        raise ValueError(f"{path}: wrong pixel count")
    return np.frombuffer(data, dtype=np.uint8).reshape(h, w)


def load_faces(face_dir):
    """Returns X (p x 400, columns = images scaled to [0,1]), subject (400,), image_no (400,)."""
    face_dir = Path(face_dir)
    cols, subj, num = [], [], []
    for s in range(1, N_SUBJ + 1):
        for i in range(1, N_IMG + 1):
            img = read_pgm(face_dir / f"s{s}" / f"{i}.pgm")
            cols.append(img.astype(np.float64).ravel() / 255.0)
            subj.append(s - 1)
            num.append(i)
    return np.stack(cols, axis=1), np.array(subj), np.array(num)


def load_fashion_pool(gz_path):
    """Fashion-MNIST idx3 file -> (10000, 28, 28) uint8. Pure numpy parse of the idx format."""
    with gzip.open(gz_path, "rb") as f:
        raw = f.read()
    magic, n, r, c = np.frombuffer(raw[:16], dtype=">u4")
    assert magic == 2051 and (r, c) == (28, 28) and len(raw) == 16 + n * r * c
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, r, c)


def load_mednist_pool(tar_path, per_class=200, seed=12345):
    """Pick `per_class` random images from each MedNIST class (decoded in memory, nothing written
    to disk). Returns (n, 64, 64) uint8 and the class names."""
    pat = re.compile(r"^MedNIST/(AbdomenCT|BreastMRI|CXR|ChestCT|Hand|HeadCT)/\d+\.jpeg$")
    members = {}
    with tarfile.open(tar_path, "r:gz") as t:
        for m in t:
            if m.isfile() and pat.match(m.name):
                members.setdefault(m.name.split("/")[1], []).append(m.name)
        rng = np.random.default_rng(seed)
        chosen = []
        for cls in sorted(members):
            names = sorted(members[cls])
            chosen += [(cls, n) for n in rng.choice(names, per_class, replace=False)]
        want = {n: cls for cls, n in chosen}
        out = {}
        for m in t:  # second pass (tar.gz is sequential)
            if m.name in want:
                im = Image.open(io.BytesIO(t.extractfile(m).read())).convert("L")
                assert im.size == (64, 64)
                out[m.name] = np.asarray(im)
    names = [n for _, n in chosen]
    return np.stack([out[n] for n in names]), np.array([c for c, _ in chosen])


def to_face_shape(imgs_u8):
    """(n, h, w) uint8 -> p x n float matrix in [0,1], resized (bilinear) to 92 x 112."""
    cols = []
    for a in imgs_u8:
        im = Image.fromarray(a).resize((W, H), Image.BILINEAR)
        cols.append(np.asarray(im, dtype=np.float64).ravel() / 255.0)
    return np.stack(cols, axis=1)


# ----------------------------------------------------------------------------------------------
# 2.  PCA  (lecture C2)
# ----------------------------------------------------------------------------------------------
class PCA:
    """PCA by SVD of the mean-centred p x n matrix (C2 sec 1.4.4-1.4.5)."""

    def fit(self, X):
        self.n = X.shape[1]
        self.mean = X.mean(axis=1, keepdims=True)
        U, s, _ = np.linalg.svd(X - self.mean, full_matrices=False)
        self.U, self.s = U, s
        self.var = s ** 2 / (self.n - 1)          # eigenvalues of the covariance matrix
        return self

    def transform(self, X, k):                    # y = P_k^T (x - mean)
        return self.U[:, :k].T @ (X - self.mean)

    def reconstruct(self, X, k):                  # x_hat = mean + P_k y
        return self.mean + self.U[:, :k] @ self.transform(X, k)

    def dffs(self, X, k):
        """Distance From Face Space = norm of what the first k eigenfaces cannot explain."""
        R = (X - self.mean) - self.U[:, :k] @ self.transform(X, k)
        return np.linalg.norm(R, axis=0)


# ----------------------------------------------------------------------------------------------
# 3.  Classifiers on feature vectors z (k x N, columns = samples)
# ----------------------------------------------------------------------------------------------
class IndicatorRegression:
    """Lecture C3: W = Y Z^T (Z Z^T)^-1 with an affine term (row of ones appended to Z)."""
    name = "Indicator regression (C3)"

    def fit(self, Z, y):
        self.classes = np.unique(y)
        Y = (self.classes[:, None] == y[None, :]).astype(float)         # K x N indicator matrix
        Za = np.vstack([Z, np.ones((1, Z.shape[1]))])
        self.W = Y @ np.linalg.pinv(Za)       # == Y Z^T (Z Z^T)^-1 when Z Z^T is invertible
        return self

    def scores(self, Z):                       # K x M fitted outputs
        return self.W[:, :-1] @ Z + self.W[:, -1:]

    def predict(self, Z):
        return self.classes[np.argmax(self.scores(Z), axis=0)]

    def unknown_score(self, Z):                # larger = less like any known class
        return -self.scores(Z).max(axis=0)


class LDA:
    """Lecture C4: Gaussian classes with a common covariance (eq 2.8-2.11)."""
    name = "LDA (C4)"

    def fit(self, Z, y):
        self.classes = np.unique(y)
        N, K = Z.shape[1], len(self.classes)
        self.pi = np.array([(y == c).mean() for c in self.classes])      # pi_k = N_k / N
        self.mu = np.stack([Z[:, y == c].mean(axis=1) for c in self.classes], axis=1)
        R = Z - self.mu[:, np.searchsorted(self.classes, y)]
        S = R @ R.T / (N - K)                                            # pooled covariance
        self.Sinv = np.linalg.pinv(S, hermitian=True)
        return self

    def scores(self, Z):                       # delta_k(x), eq 2.10
        A = self.Sinv @ self.mu
        return A.T @ Z - 0.5 * np.sum(self.mu * A, axis=0)[:, None] + np.log(self.pi)[:, None]

    def predict(self, Z):
        return self.classes[np.argmax(self.scores(Z), axis=0)]

    def unknown_score(self, Z):                # smallest Mahalanobis distance to a class mean
        d = [np.einsum("ij,ij->j", Z - m[:, None], self.Sinv @ (Z - m[:, None])) for m in self.mu.T]
        return np.min(d, axis=0)


ID_METHODS = {"reg": IndicatorRegression, "lda": LDA}


# ----------------------------------------------------------------------------------------------
# 4.  Split (35 subjects x 8 images for training, rest for test)
# ----------------------------------------------------------------------------------------------
def make_split(seed, subject, n_train_subj=35, n_train_img=8):
    rng = np.random.default_rng([seed, 0])
    train_subj = np.sort(rng.choice(N_SUBJ, n_train_subj, replace=False))
    unseen_subj = np.setdiff1d(np.arange(N_SUBJ), train_subj)
    tr, te_known = [], []
    for s in train_subj:
        idx = np.flatnonzero(subject == s)
        perm = rng.permutation(idx)
        tr += list(perm[:n_train_img])
        te_known += list(perm[n_train_img:])
    te_unseen = np.flatnonzero(np.isin(subject, unseen_subj))
    return dict(seed=int(seed), train_subjects=train_subj.tolist(), unseen_subjects=unseen_subj.tolist(),
                train_idx=sorted(int(i) for i in tr), test_known_idx=sorted(int(i) for i in te_known),
                test_unseen_idx=sorted(int(i) for i in te_unseen))


# ----------------------------------------------------------------------------------------------
# 5.  Threshold helpers + metrics
# ----------------------------------------------------------------------------------------------
def auc(score_pos, score_neg):
    """Area under the ROC curve = P(random positive scores higher than random negative)."""
    sp, sn = np.asarray(score_pos), np.asarray(score_neg)
    return float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())


def roc_points(score_pos, score_neg):
    allv = np.sort(np.unique(np.concatenate([score_pos, score_neg])))[::-1]
    thr = np.concatenate([[allv[0] + 1], allv])
    fpr = np.array([(score_neg >= t).mean() for t in thr])
    tpr = np.array([(score_pos >= t).mean() for t in thr])
    return fpr, tpr


# ----------------------------------------------------------------------------------------------
# 6.  Face RECOGNITION (face vs non-face) - trained on FACES ONLY (the PDF gives non-faces only as test data)
#     Method: distance from face space (DFFS), lecture C2:  a face is rebuilt well from the first k
#     eigenfaces, a non-face is not.  Face  <=>  DFFS(x) <= tau.
# ----------------------------------------------------------------------------------------------
RECOG_KS = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150]
RECOG_VAR = 0.90         # C2 sec 1.4.5: keep the PCs that explain a pre-set share (90%) of the variance
RECOG_PCTL = 95          # tau = this percentile of DFFS of held-out-people faces  ->  ~5% of new faces rejected


def cv_recog(X_face, face_subj, ks, rng, n_folds=5):
    """Subject-grouped CV on the training faces: each fold holds out 7 whole people (like the unseen
    test people), PCA is re-fitted on the other people.  Returns, for each k, the held-out DFFS of every
    training face and the mean relative reconstruction error  mean(DFFS/||x||)."""
    subs = rng.permutation(np.unique(face_subj))
    fold = np.zeros(X_face.shape[1], int)
    for f, chunk in enumerate(np.array_split(subs, n_folds)):
        fold[np.isin(face_subj, chunk)] = f
    d = {k: np.zeros(X_face.shape[1]) for k in ks}
    for f in range(n_folds):
        va = fold == f
        pca = PCA().fit(X_face[:, ~va])
        for k in ks:
            d[k][va] = pca.dffs(X_face[:, va], k)
    nrm = np.linalg.norm(X_face, axis=0)
    return {k: dict(dffs=d[k], mean_rel_err=float(np.mean(d[k] / nrm))) for k in ks}


def choose_recog(cv, pca, var_share=RECOG_VAR, pctl=RECOG_PCTL):
    """k = number of eigenfaces explaining `var_share` of the variance of the TRAINING faces (C2 rule);
    tau = `pctl`-th percentile of the held-out-people DFFS at that k (from CV)."""
    k = int(np.searchsorted(np.cumsum(pca.var) / pca.var.sum(), var_share) + 1)
    return k, float(np.percentile(cv[k]["dffs"], pctl))


# ----------------------------------------------------------------------------------------------
# 7.  Face IDENTIFICATION: cross-validation + open-set rejection threshold
# ----------------------------------------------------------------------------------------------
def cv_identify(X, y, ks, rng, n_folds=4):
    """Stratified CV inside the training set: each fold holds out 2 of the 8 images of every person.
    PCA is re-fitted on the training part of every fold (no leakage). Returns {method: {k: acc}}."""
    fold = np.zeros(len(y), int)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for f, part in enumerate(np.array_split(idx, n_folds)):
            fold[part] = f
    acc = {m: {k: [] for k in ks} for m in ID_METHODS}
    for f in range(n_folds):
        tr, va = fold != f, fold == f
        pca = PCA().fit(X[:, tr])
        for k in ks:
            Ztr, Zva = pca.transform(X[:, tr], k), pca.transform(X[:, va], k)
            for m, C in ID_METHODS.items():
                acc[m][k].append(np.mean(C().fit(Ztr, y[tr]).predict(Zva) == y[va]))
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in acc.items()}


def cv_openset(X, y, method, k, rng, repeats=10, n_unknown=5):
    """Learn the 'unknown person' threshold.  Each repeat: pretend `n_unknown` of the training people
    are strangers (never shown to the model); train on the other people (6 images each) and score
      - their 2 remaining images (should be accepted AND named correctly),
      - all images of the strangers (should be rejected).
    Returns (threshold tau, balanced score, curves).  'Unknown if unknown_score > tau'."""
    people = np.unique(y)
    kn_score, kn_ok, unk_score = [], [], []
    for _ in range(repeats):
        strangers = rng.choice(people, n_unknown, replace=False)
        tr, va_known, va_unk = [], [], []
        for c in people:
            idx = rng.permutation(np.flatnonzero(y == c))
            if c in strangers:
                va_unk += list(idx)
            else:
                tr += list(idx[:6]); va_known += list(idx[6:])
        tr, va_known, va_unk = map(np.array, (tr, va_known, va_unk))
        pca = PCA().fit(X[:, tr])
        kk = min(k, len(tr) - len(people) + n_unknown - 5)      # keep within the rank limit of LDA
        clf = ID_METHODS[method]().fit(pca.transform(X[:, tr], kk), y[tr])
        Zk, Zu = pca.transform(X[:, va_known], kk), pca.transform(X[:, va_unk], kk)
        kn_score.append(clf.unknown_score(Zk)); kn_ok.append(clf.predict(Zk) == y[va_known])
        unk_score.append(clf.unknown_score(Zu))
    kn_score, kn_ok, unk_score = map(np.concatenate, (kn_score, kn_ok, unk_score))
    cand = np.unique(np.concatenate([kn_score, unk_score]))
    cand = np.concatenate([[cand[0] - 1e-9], (cand[:-1] + cand[1:]) / 2, [cand[-1] + 1e-9]])
    a = np.array([np.mean((kn_score <= t) & kn_ok) for t in cand])   # known, accepted and correct
    b = np.array([np.mean(unk_score > t) for t in cand])             # stranger rejected
    bal = (a + b) / 2
    best = np.flatnonzero(bal >= bal.max() - 1e-12)
    t = float(cand[best[len(best) // 2]])
    return t, float(bal.max()), dict(thr=cand, known_ok=a, stranger_rej=b)


# ----------------------------------------------------------------------------------------------
# 8.  The complete classification experiment for one seed
# ----------------------------------------------------------------------------------------------
ID_KS = [5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150, 170]


def get_nonface_sets(seed, fashion_pool, mednist_pool, mednist_cls):
    """TEST-ONLY non-faces: 120 Fashion-MNIST images and 120 MedNIST images (20 per class)."""
    rng = np.random.default_rng([seed, 1])
    fash = rng.permutation(len(fashion_pool))[:120]
    med = np.concatenate([rng.permutation(np.flatnonzero(mednist_cls == c))[:20] for c in np.unique(mednist_cls)])
    return dict(fashion_test=to_face_shape(fashion_pool[fash]), mednist_test=to_face_shape(mednist_pool[med]),
                mednist_test_cls=mednist_cls[med])


def run_experiment(seed, X, subject, fashion_pool, mednist_pool, mednist_cls):
    """Everything for one seed: split -> choices by CV on the 280 training faces only -> test results."""
    sp = make_split(seed, subject)
    tr, tk, tu = map(np.array, (sp["train_idx"], sp["test_known_idx"], sp["test_unseen_idx"]))
    Xtr, ytr = X[:, tr], subject[tr]
    nf = get_nonface_sets(seed, fashion_pool, mednist_pool, mednist_cls)
    rng = np.random.default_rng([seed, 2])
    res = dict(seed=seed, split=sp)
    pca = PCA().fit(Xtr)                                   # eigenfaces from the 280 training images only
    groups = {"known (35 subj x 2 imgs)": X[:, tk], "unseen subjects (5 x 10 imgs)": X[:, tu],
              "non-face: Fashion test": nf["fashion_test"], "non-face: MedNIST test": nf["mednist_test"]}

    # ---- recognition: k and tau from CV on training faces only; test images touched once
    k90 = int(np.searchsorted(np.cumsum(pca.var) / pca.var.sum(), RECOG_VAR) + 1)
    cvr = cv_recog(Xtr, ytr, sorted(set(RECOG_KS + [k90])), rng)
    k_r, tau_r = choose_recog(cvr, pca)
    res["recog_cv_mean_rel_err"] = {int(k): v["mean_rel_err"] for k, v in cvr.items()}
    res["recog_cv_face_dffs_pctl"] = {int(k): [float(np.percentile(v["dffs"], q)) for q in (50, 90, 95, 99)] for k, v in cvr.items()}
    res["recog_chosen"] = dict(k=k_r, tau=tau_r, rule=f"k = eigenfaces for {int(RECOG_VAR*100)}% of training variance (C2); tau = {RECOG_PCTL}th percentile of held-out-people DFFS")
    sc = {g: -pca.dffs(Z, k_r) for g, Z in groups.items()}           # score = -DFFS (higher = more face-like)
    accept = {g: float((v >= -tau_r).mean()) for g, v in sc.items()}
    face_sc = np.concatenate([sc[g] for g in list(groups)[:2]]); nonf_sc = np.concatenate([sc[g] for g in list(groups)[2:]])
    tp, tn = (face_sc >= -tau_r).mean(), (nonf_sc < -tau_r).mean()
    res["recog_test"] = dict(accept_rate=accept, face_accuracy=float(tp), nonface_accuracy=float(tn),
                             overall_accuracy=float(((face_sc >= -tau_r).sum() + (nonf_sc < -tau_r).sum()) / (len(face_sc) + len(nonf_sc))),
                             balanced_accuracy=float((tp + tn) / 2), auc=auc(face_sc, nonf_sc),
                             auc_vs_fashion=auc(face_sc, sc["non-face: Fashion test"]), auc_vs_mednist=auc(face_sc, sc["non-face: MedNIST test"]))
    # diagnostic ONLY (nothing is chosen from it): how separable are faces / non-faces for every k?
    diag = {}
    for k in RECOG_KS:
        s_k = {g: -pca.dffs(Z, k) for g, Z in groups.items()}
        fs = np.concatenate([s_k[g] for g in list(groups)[:2]])
        diag[int(k)] = dict(auc_fashion=auc(fs, s_k["non-face: Fashion test"]), auc_mednist=auc(fs, s_k["non-face: MedNIST test"]))
    res["diag_auc_vs_k"] = diag
    res["_scores"] = sc

    # ---- identification: choose classifier / k by CV on training faces, then the stranger threshold
    cvi = cv_identify(Xtr, ytr, ID_KS, rng)
    res["id_cv"] = {m: {int(k): v for k, v in d.items()} for m, d in cvi.items()}
    res["id_chosen"] = {}
    for m in ID_METHODS:
        k = sorted(cvi[m], key=lambda kk: (-round(cvi[m][kk], 9), kk))[0]
        res["id_chosen"][m] = dict(k=int(k), cv_acc=cvi[m][k])
    id_best = sorted(ID_METHODS, key=lambda m: (-round(res["id_chosen"][m]["cv_acc"], 9), m))[0]
    res["id_best_method"] = id_best
    res["id_test"] = {}
    for m, C in ID_METHODS.items():
        k = res["id_chosen"][m]["k"]
        clf = C().fit(pca.transform(Xtr, k), ytr)
        Zk, Zu = pca.transform(X[:, tk], k), pca.transform(X[:, tu], k)
        pred = clf.predict(Zk)
        d = dict(k=k, closed_set_acc=float(np.mean(pred == subject[tk])),
                 n_correct=int(np.sum(pred == subject[tk])), n_test=int(len(tk)))
        tau, bal, curves = cv_openset(Xtr, ytr, m, k, np.random.default_rng([seed, 3]))
        su_k, su_u = clf.unknown_score(Zk), clf.unknown_score(Zu)
        d.update(tau=tau, tau_cv_balance=bal,
                 known_correct_and_accepted=float(np.mean((su_k <= tau) & (pred == subject[tk]))),
                 known_rejected=float(np.mean(su_k > tau)), unseen_rejected=float(np.mean(su_u > tau)))
        res["id_test"][m] = d
        if m == id_best:
            res["_id_best"] = dict(pred=pred, truth=subject[tk], k=k, tau=tau, curves=curves)

    # ---- end-to-end system: recognition (DFFS) then identification (best classifier) ----
    kb = res["id_chosen"][id_best]["k"]
    clf = ID_METHODS[id_best]().fit(pca.transform(Xtr, kb), ytr)
    tau = res["id_test"][id_best]["tau"]

    def pipeline(Xq):
        is_face = pca.dffs(Xq, k_r) <= tau_r
        Zq = pca.transform(Xq, kb)
        known = clf.unknown_score(Zq) <= tau
        return is_face, np.where(is_face & known, clf.predict(Zq), -1)   # -1 = "not a face" or "unknown person"

    out = {}
    isf, lab = pipeline(X[:, tk]); out["known images"] = dict(n=len(tk), says_face=float(isf.mean()),
        named_correctly=float(np.mean(lab == subject[tk])))
    isf, lab = pipeline(X[:, tu]); out["unseen-subject images"] = dict(n=len(tu), says_face=float(isf.mean()),
        labelled_unknown=float(np.mean(lab == -1)), wrongly_given_a_name=float(np.mean(lab != -1)))
    for g, Z in [("Fashion non-faces", nf["fashion_test"]), ("MedNIST non-faces", nf["mednist_test"])]:
        isf, lab = pipeline(Z); out[g] = dict(n=Z.shape[1], says_face=float(isf.mean()), rejected_overall=float(np.mean(lab == -1)))
    res["pipeline"] = out
    res["_nf"] = nf
    return res
