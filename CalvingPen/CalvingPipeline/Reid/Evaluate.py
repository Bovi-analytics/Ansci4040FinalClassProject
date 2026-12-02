"""Does re-ID work between calving-pen recordings? (the positive control)

Every calving window shows the pen's cow; windows of the same pen and day
(different parts or windows of that day's recording, hours apart) show the
same cow, other pens and days show other cows. For each crop, the most alike
crop **from another window** is found (never its own window, so neighbouring
frames cannot help) and checked: same cow or not. Also per window: is the
most alike other window the same cow, and how well do same-cow and
different-cow similarities separate (AUC: 0.5 = chance, 1 = perfect).

``PenCow`` takes the cow of a window (its largest track, usable crops only),
``Groups`` says which windows are the same cow (default: pen + day from the
name), ``CrossWindowReid`` scores, ``SimilarityFigure`` draws the same-cow vs
different-cow similarity of the calving and (optionally) parlor crops.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .Identity import Parts3


def Vectors(Bands):
    """One unit vector per crop: the 3 body thirds, both orientations."""
    A, B = Parts3(Bands)
    V = np.concatenate([A, B], 1)
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)


def PenCow(Crops, Bands, MinCrops=5, AllTracks=False):
    """(crops, bands) of the window's cow: the track with the most usable
    crops (``Gated`` if present), or all usable crops with ``AllTracks``."""
    Ok = Crops.Gated.to_numpy(dtype=bool, copy=True) if "Gated" in Crops else np.ones(len(Crops), bool)
    if "NonCow" in Crops:
        Ok &= ~Crops.NonCow.to_numpy()
    if not AllTracks and Ok.any():
        Top = Crops[Ok].TrackId.value_counts().index[0]
        Ok &= Crops.TrackId.to_numpy() == Top
    if Ok.sum() < MinCrops:
        return None, None
    return Crops[Ok].reset_index(drop=True), Bands[Ok]


def PenDay(Name):
    """Default group: pen + day from a calving folder name (CalvingPen3Nov12Cow4Win1Old -> Pen3Nov12)."""
    Found = re.search(r"Pen(\d+)([A-Z][a-z]{2}\d{1,2})", Name)
    return f"Pen{Found.group(1)}{Found.group(2)}" if Found else Name


def CrossWindowReid(Items) -> tuple:
    """``Items``: list of (window name, group, bands of its cow's crops).
    Returns (summary dict, per-window table, same-cow and different-cow
    similarity arrays)."""
    Names = np.concatenate([[N] * len(B) for N, _, B in Items])
    Group = np.concatenate([[G] * len(B) for _, G, B in Items])
    X = np.concatenate([Vectors(B) for _, _, B in Items])
    S = X @ X.T
    Other = Names[:, None] != Names[None, :]
    SameCow = (Group[:, None] == Group[None, :]) & Other
    DiffCow = Group[:, None] != Group[None, :]
    # crop level: nearest crop in another window
    Masked = np.where(Other, S, -np.inf)
    Nearest = Masked.argmax(1)
    Has = SameCow.any(1)                                   # crops whose cow is also in another window
    Hit = Group[Nearest] == Group
    Chance = (SameCow.sum(1) / Other.sum(1))[Has]
    # window level
    Means = {N: X[Names == N].mean(0) for N, _, _ in Items}
    Rows = []
    for N, G, B in Items:
        Q = Means[N] / np.linalg.norm(Means[N])
        Others = [(M, H, float(Q @ (Means[M] / np.linalg.norm(Means[M])))) for M, H, _ in Items if M != N]
        Others.sort(key=lambda T: -T[2])
        SameExists = any(H == G for _, H, _ in Others)
        Sel = Names == N
        Rows.append({"Window": N, "Cow": G, "Crops": int(Sel.sum()),
                     "NearestWindow": Others[0][0], "SameCow": Others[0][1] == G if SameExists else None,
                     "CropHits": round(float(Hit[Sel & Has].mean()), 2) if (Sel & Has).any() else None,
                     "CropChance": round(float((SameCow.sum(1) / Other.sum(1))[Sel & Has].mean()), 2) if (Sel & Has).any() else None})
    Table = pd.DataFrame(Rows)
    Same, Diff = S[SameCow], S[DiffCow]
    if len(Same) > 20000 or len(Diff) > 20000:          # AUC on a sample (the full table would not fit in memory)
        Rng = np.random.default_rng(0)
        A, B = Rng.choice(Same, 20000), Rng.choice(Diff, 20000)
        Auc = float(np.mean(A[:, None] > B[None, :2000]))
    else:
        Auc = float(np.mean(Same[:, None] > Diff[None, :])) if len(Same) and len(Diff) else float("nan")
    Summary = {"Windows": len(Items), "Cows": len(set(G for _, G, _ in Items)), "CropsTested": int(Has.sum()),
               "NearestCropSameCow": round(float(Hit[Has].mean()), 3), "Chance": round(float(Chance.mean()), 3),
               "NearestWindowSameCow": f"{int(Table.SameCow.fillna(False).sum())} of {int(Table.SameCow.notna().sum())}",
               "SameCowSimilarity": round(float(np.median(Same)), 3), "DifferentCowSimilarity": round(float(np.median(Diff)), 3),
               "AUC": round(Auc, 3)}
    return Summary, Table, Same, Diff


def SameVsDifferent(Bands, Ids, Exclude=None):
    """Same-cow and different-cow similarities of crops labelled ``Ids``
    (pairs with equal ``Exclude``, e.g. the same moment, are left out)."""
    X = Vectors(Bands)
    S = X @ X.T
    Ids = np.asarray(Ids)
    Off = ~np.eye(len(Ids), dtype=bool)
    if Exclude is not None:
        Exclude = np.asarray(Exclude)
        Off &= Exclude[:, None] != Exclude[None, :]
    return S[(Ids[:, None] == Ids[None, :]) & Off], S[(Ids[:, None] != Ids[None, :]) & Off]


def SimilarityFigure(Panels, OutPath, Title="Same cow vs different cow"):
    """``Panels``: list of (title, same-cow similarities, different-cow
    similarities). One histogram per panel: the more the two apart, the
    easier a cow is recognised."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Fig, Axes = plt.subplots(1, len(Panels), figsize=(5.2 * len(Panels), 3.6), squeeze=False)
    Bins = np.linspace(0.2, 1.0, 41)
    for Ax, (Name, Same, Diff) in zip(Axes[0], Panels):
        Ax.hist(Diff, Bins, density=True, alpha=0.55, color="#9aa5b1", label=f"different cows (n={len(Diff):,})")
        Ax.hist(Same, Bins, density=True, alpha=0.75, color="#2b6cb0", label=f"same cow (n={len(Same):,})")
        Ax.set_title(Name, fontsize=11)
        Ax.set_xlabel("similarity (cosine)")
        Ax.set_yticks([])
        Ax.legend(fontsize=8, frameon=False, loc="upper left")
        for Spine in ("top", "right", "left"):
            Ax.spines[Spine].set_visible(False)
    Fig.suptitle(Title, fontsize=12)
    Fig.tight_layout()
    Fig.savefig(OutPath, dpi=150)
    plt.close(Fig)
    return Path(OutPath)


# ---------------------------------------------------------------- look at a match by eye

def Clock(Seconds):
    """Video time as h:mm:ss, to find the moment in the video."""
    Seconds = int(round(float(Seconds)))
    return f"{Seconds // 3600}:{Seconds % 3600 // 60:02d}:{Seconds % 60:02d}"


def SampleRow(Crops, Count=6):
    """``Count`` crops spread over time: (image path, "h:mm:ss") pairs."""
    C = Crops.sort_values("TimeSeconds")
    Pick = C.iloc[np.unique(np.linspace(0, len(C) - 1, min(Count, len(C))).round().astype(int))] if len(C) else C
    return [(P, Clock(T)) for P, T in zip(Pick.FullPath, Pick.TimeSeconds)]


def ContextFrames(VideoPath, Crops, Count=2, NativeFps=None):
    """The whole video picture at ``Count`` crop times (spread over time), the
    crop's box drawn when it is smaller than the picture: (picture, "h:mm:ss")
    pairs."""
    import cv2

    from .Frames import LocalCopy
    from .ParlorStamps import _Frames

    C = Crops.sort_values("TimeSeconds")
    if not len(C):
        return []
    Pick = C.iloc[np.unique(np.linspace(0, len(C) - 1, min(Count, len(C))).round().astype(int))]
    Times = [round(float(T), 1) for T in Pick.TimeSeconds]
    Frames = _Frames(LocalCopy(VideoPath), Times, NativeFps)
    Out = []
    for T, R in zip(Times, Pick.itertuples()):
        F = Frames.get(T)
        if F is None:
            continue
        F = F.copy()
        W = F.shape[1]
        if hasattr(R, "X1") and (R.X2 - R.X1) < W * 0.95:
            cv2.rectangle(F, (int(R.X1), int(R.Y1)), (int(R.X2), int(R.Y2)), (0, 255, 255), max(1, W // 300))
        Out.append((F, Clock(T)))
    return Out


def MatchSheet(Rows, OutPath, PerRow=6, TileSize=170):
    """One picture to check a match by eye. ``Rows``: list of (row label,
    list of (image path or picture, tile text)). Each row starts with its
    label; pictures are fitted into square tiles without cropping."""
    import textwrap

    import cv2

    def Fit(Image_):
        Tile = np.full((TileSize, TileSize, 3), 30, np.uint8)
        if Image_ is None:
            return Tile
        H, W = Image_.shape[:2]
        S = TileSize / max(H, W)
        Small = cv2.resize(Image_, (max(1, int(W * S)), max(1, int(H * S))), interpolation=cv2.INTER_AREA)
        Y, X = (TileSize - Small.shape[0]) // 2, (TileSize - Small.shape[1]) // 2
        Tile[Y:Y + Small.shape[0], X:X + Small.shape[1]] = Small
        return Tile

    def Text(Tile, Words, Top=True, Scale=0.42):
        Y = 0 if Top else TileSize - 16
        cv2.rectangle(Tile, (0, Y), (TileSize, Y + 16), (0, 0, 0), -1)
        cv2.putText(Tile, Words, (3, Y + 12), cv2.FONT_HERSHEY_SIMPLEX, Scale, (255, 255, 255), 1)
        return Tile

    Lines = []
    for Label, Items in Rows:
        Head = np.full((TileSize, TileSize, 3), 45, np.uint8)
        for N, Line in enumerate(textwrap.wrap(str(Label), 18, break_long_words=True)[:7]):
            cv2.putText(Head, Line, (6, 22 + 20 * N), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        Tiles = [Head]
        for Image_, Words_ in Items[:PerRow]:
            Picture = cv2.imread(str(Image_)) if isinstance(Image_, (str, Path)) else Image_
            Tiles.append(Text(Fit(Picture), Words_, Top=False))
        Tiles += [np.full((TileSize, TileSize, 3), 30, np.uint8)] * (PerRow + 1 - len(Tiles))
        Lines.append(np.hstack(Tiles))
    cv2.imwrite(str(OutPath), np.vstack(Lines))
    return Path(OutPath)
