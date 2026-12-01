"""Named parlor crops from the parlor group's hand-timed cow list.

The parlor group (``ParlorIDMatch`` on the Shared Drive) wrote down, for one
milking, the second each cow walks into one side of the parlor
(``TimeSecond.xlsx``: seconds in the parlor video file). No detector is
needed: YOLO cannot find the cows in this fisheye view, but a person can.

1. ``ReadStamps``: the times, split into turns where the gap is > 2 min
   (one turn = one side filling up, 28 cows).
2. ``LabelStamps``: turn *i* of the list = the *i*-th turn of that side and
   milking in the BoviSync parlor report; the *k*-th cow in = stall *k*
   (``FirstCowStall`` = 1: the first cow walks to stall 1, the parlor
   group's rule; the right side of the picture = stalls 1-28). The report
   gives the cow in that stall; cows without a stall in the report stay
   unnamed.
3. ``StampCheck``: pictures around the first times, with a grid, to choose
   ``Point``: a spot every cow walks over a moment after her time.
4. ``CropStamps``: at each time + ``Offsets`` seconds, SAM 2.1 cuts out the
   cow under ``Point`` and the canonical crop is saved. The folder looks like
   a ``TrackAndCrop`` folder (Crops.csv, Tracks.csv, FirstFrame.jpg; one
   "track" per cow), so ``EmbedBands`` and ``LoadVideo`` work on it, and
   ``Stamps.csv`` gives each track's CowId.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .Canonical import CanonicalCrop, ColouredFraction, Elongation
from .Frames import LocalCopy, SampleFrames
from .Segments import CropColumns, TrackColumns, _FrameSaturation


def ReadStamps(Path_, GapSeconds=120) -> pd.DataFrame:
    """Times (s in the video) from the first column named TimeSecond of an
    .xlsx/.csv; adds Turn (1, 2, ...) and Order (1.. within the turn)."""
    Path_ = Path(Path_)
    Table = pd.read_excel(Path_) if Path_.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(Path_)
    Times = pd.to_numeric(Table["TimeSecond"], errors="coerce").dropna().astype(float).sort_values().to_numpy()
    Turn = np.r_[0, np.cumsum(np.diff(Times) > GapSeconds)] + 1
    Out = pd.DataFrame({"TimeSeconds": Times, "Turn": Turn})
    Out["Order"] = Out.groupby("Turn").cumcount() + 1
    Out.insert(0, "StampId", np.arange(1, len(Out) + 1))
    return Out


def LabelStamps(Stamps, Report, Session=1, Side="A", FirstCowStall=1, StallsPerSide=28) -> pd.DataFrame:
    """CowId per stamp from the report (see the module notes); prints how
    the turns line up (the list's turn should start a few minutes before the
    report's attach time)."""
    Turns = (Report[(Report.Session == Session) & (Report.Side == Side)]
             .groupby("Turn").TurnMinute.first().sort_values())
    Base = 0 if Side == "A" else StallsPerSide
    Rows = []
    for (N, G), (TurnName, Minute) in zip(Stamps.groupby("Turn"), Turns.items()):
        InTurn = Report[Report.Turn == TurnName].set_index("Stall").CowId
        for S in G.itertuples():
            K = S.Order if FirstCowStall == 1 else StallsPerSide + 1 - S.Order
            Rows.append({"StampId": S.StampId, "Turn": TurnName, "Stall": Base + K,
                         "CowId": InTurn.get(Base + K)})
        print(f"list turn {N}: {len(G)} cows from {G.TimeSeconds.min() / 3600:.2f} h  ->  report {TurnName}, attach "
              f"{int(Minute // 60)}:{int(Minute % 60):02d}, {InTurn.size} cows with a stall")
    Out = Stamps.rename(columns={"Turn": "ListTurn"}).merge(pd.DataFrame(Rows), on="StampId", how="left")
    Out["CowId"] = Out.CowId.astype("Int64")
    return Out


def _Frames(VideoPath, Times, NativeFps=None, Step=0.5):
    """{wanted time: frame}: one pass over the span, a frame every ``Step`` s."""
    Wanted = sorted(set(Times))
    Got, I = {}, 0
    for _, T, Frame in SampleFrames(VideoPath, 1 / Step, max(0.0, Wanted[0] - Step), Wanted[-1] + Step, NativeFps):
        while I < len(Wanted) and Wanted[I] <= T + Step / 2:
            if abs(Wanted[I] - T) <= Step / 2:
                Got[Wanted[I]] = Frame.copy()
            I += 1
    return Got


def StampCheck(VideoPath, Stamps, OutPath, Count=3, Offsets=(-2, 0, 2, 4), Width=480, NativeFps=None):
    """Pictures at the first ``Count`` times + ``Offsets`` (rows = cows,
    columns = offsets), with a 20-px grid and coordinates, to choose ``Point``
    (in the video's own pixels)."""
    Local = LocalCopy(VideoPath)
    Rows = Stamps.head(Count)
    Want = [round(T + O, 1) for T in Rows.TimeSeconds for O in Offsets]
    Frames = _Frames(Local, Want, NativeFps)
    Tiles = []
    for T in Want:
        F = Frames.get(T)
        if F is None:
            F = np.zeros((240, 352, 3), np.uint8)
        F = F.copy()
        H, W = F.shape[:2]
        for X in range(0, W, 20):
            cv2.line(F, (X, 0), (X, H), (0, 255, 255) if X % 100 == 0 else (90, 90, 90), 1)
        for Y in range(0, H, 20):
            cv2.line(F, (0, Y), (W, Y), (0, 255, 255) if Y % 100 == 0 else (90, 90, 90), 1)
        for X in range(0, W, 100):
            for Y in range(0, H, 100):
                cv2.putText(F, f"{X},{Y}", (X + 2, Y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        Scale = Width / W
        F = cv2.resize(F, None, fx=Scale, fy=Scale, interpolation=cv2.INTER_NEAREST)
        cv2.putText(F, f"{T:.1f} s", (4, F.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        Tiles.append(F)
    Grid = [np.hstack(Tiles[I:I + len(Offsets)]) for I in range(0, len(Tiles), len(Offsets))]
    cv2.imwrite(str(OutPath), np.vstack(Grid))
    return OutPath


def _MotionBox(Frame, Before, Region, MinChange=8.0, Share=0.3, Grow=0.15):
    """Box (x1, y1, x2, y2) around the moving area inside ``Region`` that
    holds the largest change between ``Before`` and ``Frame`` (the cow
    walking in): the pixels changing at least ``Share`` of that peak,
    connected to it, grown by ``Grow``. None if nothing moved."""
    A = cv2.GaussianBlur(cv2.cvtColor(Frame, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    B = cv2.GaussianBlur(cv2.cvtColor(Before, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
    Change = cv2.GaussianBlur(np.abs(A - B), (21, 21), 0)
    X1, Y1, X2, Y2 = Region
    Inside = Change[Y1:Y2, X1:X2]
    if Inside.size == 0 or Inside.max() < MinChange:
        return None
    Y, X = np.unravel_index(int(np.argmax(Inside)), Inside.shape)
    _, Labels = cv2.connectedComponents((Inside >= Share * Inside.max()).astype(np.uint8))
    Ys, Xs = np.nonzero(Labels == Labels[Y, X])
    BX1, BY1, BX2, BY2 = Xs.min() + X1, Ys.min() + Y1, Xs.max() + X1, Ys.max() + Y1
    GW, GH = (BX2 - BX1) * Grow, (BY2 - BY1) * Grow
    H, W = Frame.shape[:2]
    return [int(max(0, BX1 - GW)), int(max(0, BY1 - GH)), int(min(W - 1, BX2 + GW)), int(min(H - 1, BY2 + GH))]


def CropStamps(VideoPath, Stamps, OutputDir, Point, Offsets=(1.0, 2.0, 3.0), SegModel="sam2.1_s.pt", NativeFps=None,
               MinArea=1000, Region=None, Redo=False) -> pd.DataFrame:
    """Per stamp and offset: SAM's mask of the cow under ``Point`` (x, y in
    the video's pixels) and its canonical crop. ``Stamps`` from
    ``LabelStamps``; ``TrackId`` = ``StampId``. ``Point = "Motion"``: at each
    time, the spot inside ``Region`` (default: the right third of the
    picture, the stalls 1-28 side, away from the pit) where the picture
    changed most in the last 0.5 s, i.e. the cow walking in; SAM gets the box
    around that moving area. ``MinArea``: smaller masks (a patch, not a whole
    cow; ~2,000-5,000 px in the 352 x 240 parlor video) are dropped. Writes Crops.csv, Tracks.csv,
    FirstFrame.jpg, Stamps.csv and Run.json; skipped when done with the same
    settings."""
    from PIL import Image
    from ultralytics import SAM

    OutputDir = Path(OutputDir)
    (OutputDir / "Crops").mkdir(parents=True, exist_ok=True)
    Motion = isinstance(Point, str)
    Settings = {"Video": Path(VideoPath).name, "Point": Point if Motion else list(map(int, Point)),
                "Region": None if Region is None else list(map(int, Region)), "Offsets": list(Offsets),
                "Stamps": int(len(Stamps)), "SegModel": SegModel}
    RunPath = OutputDir / "Run.json"
    if RunPath.exists() and not Redo and json.loads(RunPath.read_text()).get("Settings") == Settings:
        print(f"{OutputDir.name}: already done; Redo=True to redo")
        return pd.read_csv(OutputDir / "Crops.csv")
    Local = LocalCopy(VideoPath)
    Want = {}
    for S in Stamps.itertuples():
        for O in Offsets:
            Want.setdefault(round(S.TimeSeconds + O, 1), []).append(S.StampId)
    Frames = _Frames(Local, list(Want) + ([round(T - 0.5, 1) for T in Want] if Motion else []), NativeFps)
    Sam = SAM(SegModel)
    Crops, Tracks, First = [], [], None
    for T in sorted(Want):
        Frame = Frames.get(T)
        if Frame is None:
            continue
        First = Frame if First is None else First
        if Motion:
            H, W = Frame.shape[:2]
            Before = Frames.get(round(T - 0.5, 1))
            Box = None if Before is None else _MotionBox(Frame, Before, Region or (int(W * 2 / 3), 0, W, H))
            if Box is None:
                continue
            Result = Sam(Frame, bboxes=[Box], verbose=False)[0]
        else:
            Result = Sam(Frame, points=[list(map(int, Point))], labels=[1], verbose=False)[0]
        if Result.masks is None or not len(Result.masks.data):
            continue
        Masks = Result.masks.data.cpu().numpy().astype(bool)
        Mask = Masks[int(np.argmax(Masks.reshape(len(Masks), -1).sum(1)))]
        if Mask.shape != Frame.shape[:2]:
            Mask = cv2.resize(Mask.astype(np.uint8), Frame.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
        if Mask.sum() < MinArea:
            continue
        Ys, Xs = np.nonzero(Mask)
        Box = [float(Xs.min()), float(Ys.min()), float(Xs.max()), float(Ys.max())]
        Pil = Image.fromarray(cv2.cvtColor(Frame, cv2.COLOR_BGR2RGB))
        Crop, CropMask = CanonicalCrop(Pil, Mask, ReturnMask=True, MinPixels=MinArea)
        if Crop is None:
            continue
        Saturation = _FrameSaturation(Frame)
        for StampId in Want[T]:
            CropPath = Path("Crops") / f"Track{StampId:05d}" / f"T{int(round(T * 10)):07d}.jpg"
            (OutputDir / CropPath).parent.mkdir(parents=True, exist_ok=True)
            Crop.save(OutputDir / CropPath, quality=90)
            Crops.append([StampId, 0, T, CropPath.as_posix(), *Box, 1.0, int(Mask.sum()), 0.0, round(Elongation(Mask), 3),
                          round((Box[2] - Box[0]) / max(Box[3] - Box[1], 1), 3), round(ColouredFraction(Crop, CropMask), 4),
                          round(Saturation, 1), False])
            Tracks.append([0, T, StampId, *Box, 1.0])
    Table = pd.DataFrame(Crops, columns=CropColumns)
    Table.to_csv(OutputDir / "Crops.csv", index=False)
    pd.DataFrame(Tracks, columns=TrackColumns).to_csv(OutputDir / "Tracks.csv", index=False)
    Stamps.to_csv(OutputDir / "Stamps.csv", index=False)
    if First is not None:
        cv2.imwrite(str(OutputDir / "FirstFrame.jpg"), First)
    RunPath.write_text(json.dumps({"Settings": Settings, "Finished": True, "Crops": len(Table),
                                   "Cows": int(Table.TrackId.nunique()) if len(Table) else 0}, indent=1))
    print(f"{OutputDir.name}: {len(Table)} crops of {Table.TrackId.nunique() if len(Table) else 0} of {len(Stamps)} cows")
    return Table


def StampSheet(OutputDir, PerCow=3, Cows=40, TileSize=110) -> Path:
    """``StampSheet.jpg``: the crops of the first ``Cows`` stamps, a row per
    cow labelled with her stall and CowId, to check the crops show one cow."""
    from .Labels import _Sheet, _Tile

    OutputDir = Path(OutputDir)
    Crops = pd.read_csv(OutputDir / "Crops.csv")
    Stamps = pd.read_csv(OutputDir / "Stamps.csv")
    Tiles = []
    for S in Stamps.head(Cows).itertuples():
        C = Crops[Crops.TrackId == S.StampId].head(PerCow)
        Label = f"{S.Turn} st{S.Stall} {'' if pd.isna(S.CowId) else int(S.CowId)}"
        Row = [_Tile(OutputDir / P, TileSize, Label) for P in C.CropPath]
        Tiles += Row + [np.full((TileSize, TileSize, 3), 30, np.uint8)] * (PerCow - len(Row))
    Out = OutputDir / "StampSheet.jpg"
    cv2.imwrite(str(Out), _Sheet(Tiles, PerCow * 4, TileSize))
    return Out


def TeamPool(ZipPath, OrderPath, OutputDir, FrameSize=(240, 352), MinPixels=200) -> pd.DataFrame:
    """The parlor group's own named crops as a pool folder: ``ZipPath`` holds
    one masked crop per hand-timed cow (``crop_<second>s.png``, black
    background), ``OrderPath`` (``CleanedNov17MilkingRight.xlsx``) gives the
    cow (``EART``) of each place in the order (``MilkOrder``: the *n*-th
    time). Each crop gets the same canonical form as ours (upright, grey
    background, contrast stretched, 224 x 224). Writes Crops/, Crops.csv,
    Tracks.csv, Stamps.csv (CowId per cow), FirstFrame.jpg (a blank of the
    parlor video's size, so the gates scale) and Run.json."""
    import re
    import zipfile

    from PIL import Image

    OutputDir = Path(OutputDir)
    (OutputDir / "Crops").mkdir(parents=True, exist_ok=True)
    Order = pd.read_excel(OrderPath) if str(OrderPath).lower().endswith((".xlsx", ".xls")) else pd.read_csv(OrderPath)
    CowOf = dict(zip(pd.to_numeric(Order.MilkOrder, errors="coerce"), pd.to_numeric(Order.EART, errors="coerce")))
    Images = {}
    with zipfile.ZipFile(ZipPath) as Z:
        for Name in Z.namelist():
            Found = re.search(r"crop_(\d+(?:\.\d+)?)s\.png$", Name)
            if Found:
                Images[float(Found.group(1))] = cv2.imdecode(np.frombuffer(Z.read(Name), np.uint8), cv2.IMREAD_COLOR)
    Crops, Stamps = [], []
    for N, T in enumerate(sorted(Images), 1):
        Image_ = Images[T]
        Cow = CowOf.get(N)
        Stamps.append({"StampId": N, "TimeSeconds": T, "Order": N, "CowId": None if pd.isna(Cow) else int(Cow)})
        if Image_ is None:
            continue
        Mask = Image_.max(axis=2) > 12                       # the cow; the rest is black
        Crop, CropMask = CanonicalCrop(Image.fromarray(cv2.cvtColor(Image_, cv2.COLOR_BGR2RGB)), Mask, ReturnMask=True,
                                       MinPixels=MinPixels)
        if Crop is None:
            continue
        CropPath = Path("Crops") / f"Track{N:05d}" / f"T{int(round(T * 10)):07d}.jpg"
        (OutputDir / CropPath).parent.mkdir(parents=True, exist_ok=True)
        Crop.save(OutputDir / CropPath, quality=95)
        H, W = Mask.shape
        Crops.append([N, 0, T, CropPath.as_posix(), 0.0, 0.0, float(W), float(H), 1.0, int(Mask.sum()), 0.0,
                      round(Elongation(Mask), 3), round(W / max(H, 1), 3), round(ColouredFraction(Crop, CropMask), 4),
                      40.0, False])
    Table = pd.DataFrame(Crops, columns=CropColumns)
    Table.to_csv(OutputDir / "Crops.csv", index=False)
    Table[["Tick", "TimeSeconds", "TrackId", "X1", "Y1", "X2", "Y2", "Confidence"]].to_csv(OutputDir / "Tracks.csv", index=False)
    pd.DataFrame(Stamps).astype({"CowId": "Int64"}).to_csv(OutputDir / "Stamps.csv", index=False)
    cv2.imwrite(str(OutputDir / "FirstFrame.jpg"), np.zeros((*FrameSize, 3), np.uint8))
    (OutputDir / "Run.json").write_text(json.dumps({"Source": str(ZipPath), "Order": str(OrderPath), "Crops": len(Table),
                                                    "Named": int(sum(S["CowId"] is not None for S in Stamps))}, indent=1))
    print(f"{OutputDir.name}: {len(Table)} crops of {len(Images)} timed cows, "
          f"{sum(S['CowId'] is not None for S in Stamps)} with a farm ID")
    return Table


def TeamMultiPool(CropDir, CatalogPath, OutputDir, FrameSize=(240, 352), MinPixels=200) -> pd.DataFrame:
    """The parlor group's crops with several images per cow (``CropDir``:
    ``Nov17M1CowCropMulti``, masked crops on black, ``crop_<second>s_<EART>.png``;
    ``CatalogPath``: ``crop_mapping_catalog.xlsx`` with CowOrder,
    TargetCenterSecond, ActualFrameSecond, EART, Filename). ``TrackId`` =
    CowOrder, so all images of one cow walking in form one track. Same
    canonical form as ``TeamPool``. Writes Crops/, Crops.csv, Tracks.csv,
    Stamps.csv (CowId per CowOrder, empty for UNKNOWN), FirstFrame.jpg and
    Run.json; skipped when done for the same catalog."""
    from PIL import Image

    CropDir, OutputDir = Path(CropDir), Path(OutputDir)
    Catalog = pd.read_excel(CatalogPath) if str(CatalogPath).lower().endswith((".xlsx", ".xls")) else pd.read_csv(CatalogPath)
    Stamp = {"Source": str(CropDir), "Catalog": str(CatalogPath), "Rows": len(Catalog)}
    RunPath = OutputDir / "Run.json"
    if RunPath.exists() and (OutputDir / "Crops.csv").exists():
        Old = json.loads(RunPath.read_text())
        if all(Old.get(K) == V for K, V in Stamp.items()):
            print(f"{OutputDir.name}: already made ({Old.get('Crops')} crops)")
            return pd.read_csv(OutputDir / "Crops.csv")
    (OutputDir / "Crops").mkdir(parents=True, exist_ok=True)
    Crops = []
    for R in Catalog.itertuples():
        Image_ = cv2.imread(str(CropDir / str(R.Filename)))
        if Image_ is None:
            continue
        Mask = Image_.max(axis=2) > 12                       # the cow; the rest is black
        Crop, CropMask = CanonicalCrop(Image.fromarray(cv2.cvtColor(Image_, cv2.COLOR_BGR2RGB)), Mask, ReturnMask=True,
                                       MinPixels=MinPixels)
        if Crop is None:
            continue
        N, T = int(R.CowOrder), float(R.ActualFrameSecond)
        CropPath = Path("Crops") / f"Track{N:05d}" / f"T{int(round(T * 10)):07d}.jpg"
        (OutputDir / CropPath).parent.mkdir(parents=True, exist_ok=True)
        Crop.save(OutputDir / CropPath, quality=95)
        H, W = Mask.shape
        Crops.append([N, 0, T, CropPath.as_posix(), 0.0, 0.0, float(W), float(H), 1.0, int(Mask.sum()), 0.0,
                      round(Elongation(Mask), 3), round(W / max(H, 1), 3), round(ColouredFraction(Crop, CropMask), 4),
                      40.0, False])
    Table = pd.DataFrame(Crops, columns=CropColumns)
    Table.to_csv(OutputDir / "Crops.csv", index=False)
    Table[["Tick", "TimeSeconds", "TrackId", "X1", "Y1", "X2", "Y2", "Confidence"]].to_csv(OutputDir / "Tracks.csv", index=False)
    Cows = Catalog.groupby("CowOrder").agg(TimeSeconds=("TargetCenterSecond", "first"), EART=("EART", "first")).reset_index()
    pd.DataFrame({"StampId": Cows.CowOrder.astype(int), "TimeSeconds": Cows.TimeSeconds, "Order": Cows.CowOrder.astype(int),
                  "CowId": pd.to_numeric(Cows.EART, errors="coerce").astype("Int64")}).to_csv(OutputDir / "Stamps.csv", index=False)
    cv2.imwrite(str(OutputDir / "FirstFrame.jpg"), np.zeros((*FrameSize, 3), np.uint8))
    RunPath.write_text(json.dumps({**Stamp, "Crops": len(Table), "Cows": int(Table.TrackId.nunique())}, indent=1))
    print(f"{OutputDir.name}: {len(Table)} crops of {Table.TrackId.nunique()} cows ({len(Catalog)} in the catalog)")
    return Table


# ---------------------------------------------------------------- cows standing in the stalls nearest the camera

def BoxCrops(VideoPath, Report, Session, Boxes, OutputDir, OffsetMinutes, AfterAttach=(1.0, 2.0, 3.0, 4.0),
             SegModel="sam2.1_s.pt", NativeFps=None, MinArea=800, Redo=False) -> pd.DataFrame:
    """While each turn stands (``AfterAttach`` minutes after its attach time),
    SAM cuts out the cow inside each of ``Boxes`` ({name: (side "A"/"B",
    (x1, y1, x2, y2))} in the video's pixels: the stalls nearest the camera).
    ``OffsetMinutes``: the clock time the video starts (Clock.json). One
    "track" per turn and box (``TrackId`` = turn number * 100 + box number);
    ``Boxes.csv`` says which turn, side and box each track is. Writes Crops/,
    Crops.csv, Tracks.csv, Boxes.csv, FirstFrame.jpg, Run.json."""
    from PIL import Image
    from ultralytics import SAM

    OutputDir = Path(OutputDir)
    (OutputDir / "Crops").mkdir(parents=True, exist_ok=True)
    Settings = {"Video": Path(VideoPath).name, "Session": int(Session), "AfterAttach": list(AfterAttach),
                "Boxes": {K: [S, list(map(int, B))] for K, (S, B) in Boxes.items()}, "Offset": float(OffsetMinutes)}
    RunPath = OutputDir / "Run.json"
    if RunPath.exists() and not Redo and json.loads(RunPath.read_text()).get("Settings") == Settings:
        print(f"{OutputDir.name}: already done; Redo=True to redo")
        return pd.read_csv(OutputDir / "Crops.csv")
    Turns = (Report[Report.Session == Session].groupby("Turn")
             .agg(Side=("Side", "first"), Minute=("TurnMinute", "first")).sort_values("Minute").reset_index())
    Want, Meta = {}, []
    for N, Turn in enumerate(Turns.itertuples(), 1):
        for B, (Name, (Side, Box)) in enumerate(Boxes.items(), 1):
            if Side != Turn.Side:
                continue
            TrackId = N * 100 + B
            Meta.append({"TrackId": TrackId, "Turn": Turn.Turn, "Side": Side, "Box": Name, "TurnMinute": Turn.Minute})
            for A in AfterAttach:
                T = round((Turn.Minute + A - OffsetMinutes) * 60, 1)
                if T >= 0:
                    Want.setdefault(T, []).append((TrackId, Box))
    if not Want:
        raise ValueError("No turn of this milking falls in this video (check Session and the video's clock)")
    Frames = _Frames(LocalCopy(VideoPath), list(Want), NativeFps)
    Sam = SAM(SegModel)
    Crops, First = [], None
    for T in sorted(Want):
        Frame = Frames.get(T)
        if Frame is None:
            continue
        First = Frame if First is None else First
        Pil = Image.fromarray(cv2.cvtColor(Frame, cv2.COLOR_BGR2RGB))
        for TrackId, Box in Want[T]:
            Result = Sam(Frame, bboxes=[list(map(int, Box))], verbose=False)[0]
            if Result.masks is None or not len(Result.masks.data):
                continue
            Mask = Result.masks.data.cpu().numpy().astype(bool)[0]
            if Mask.shape != Frame.shape[:2]:
                Mask = cv2.resize(Mask.astype(np.uint8), Frame.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
            if Mask.sum() < MinArea:
                continue
            Crop, CropMask = CanonicalCrop(Pil, Mask, ReturnMask=True, MinPixels=MinArea)
            if Crop is None:
                continue
            Ys, Xs = np.nonzero(Mask)
            BoxOut = [float(Xs.min()), float(Ys.min()), float(Xs.max()), float(Ys.max())]
            CropPath = Path("Crops") / f"Track{TrackId:05d}" / f"T{int(round(T * 10)):07d}.jpg"
            (OutputDir / CropPath).parent.mkdir(parents=True, exist_ok=True)
            Crop.save(OutputDir / CropPath, quality=90)
            Crops.append([TrackId, 0, T + OffsetMinutes * 60, CropPath.as_posix(), *BoxOut, 1.0, int(Mask.sum()), 0.0,
                          round(Elongation(Mask), 3), round((BoxOut[2] - BoxOut[0]) / max(BoxOut[3] - BoxOut[1], 1), 3),
                          round(ColouredFraction(Crop, CropMask), 4), round(_FrameSaturation(Frame), 1), False])
    Table = pd.DataFrame(Crops, columns=CropColumns)
    Table.to_csv(OutputDir / "Crops.csv", index=False)
    Table[["Tick", "TimeSeconds", "TrackId", "X1", "Y1", "X2", "Y2", "Confidence"]].to_csv(OutputDir / "Tracks.csv", index=False)
    pd.DataFrame(Meta).to_csv(OutputDir / "Boxes.csv", index=False)
    if First is not None:
        cv2.imwrite(str(OutputDir / "FirstFrame.jpg"), First)
    RunPath.write_text(json.dumps({"Settings": Settings, "Crops": len(Table), "Tracks": int(Table.TrackId.nunique())}, indent=1))
    print(f"{OutputDir.name}: {len(Table)} crops of {Table.TrackId.nunique()} turn x box pairs ({len(Turns)} turns)")
    return Table


def BoxCheck(VideoPath, Report, Session, Boxes, OutPath, OffsetMinutes, Turns=4, AfterAttach=2.0, Width=480, NativeFps=None):
    """One picture per turn (``AfterAttach`` min after attach) with the boxes
    drawn, to check that each box holds one standing cow."""
    T = (Report[Report.Session == Session].groupby("Turn").TurnMinute.first().sort_values().head(Turns))
    Times = [round((M + AfterAttach - OffsetMinutes) * 60, 1) for M in T]
    Frames = _Frames(LocalCopy(VideoPath), Times, NativeFps)
    Tiles = []
    for Name, Time in zip(T.index, Times):
        F = Frames.get(Time)
        if F is None:
            continue
        F = F.copy()
        for Key, (Side, (X1, Y1, X2, Y2)) in Boxes.items():
            cv2.rectangle(F, (int(X1), int(Y1)), (int(X2), int(Y2)), (0, 255, 255) if Side == "A" else (255, 0, 255), 1)
            cv2.putText(F, Key, (int(X1) + 2, int(Y1) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        F = cv2.resize(F, None, fx=Width / F.shape[1], fy=Width / F.shape[1])
        cv2.putText(F, Name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        Tiles.append(F)
    if Tiles:
        cv2.imwrite(str(OutPath), np.hstack(Tiles))
    return OutPath


def CalibrateBoxes(BoxCrops_, BoxBands, BoxMeta, TeamCrops, TeamBands, TeamStamps, Report, Session=1, Side="A",
                   GapSeconds=120):
    """Which stall each box is, from the parlor group's crops of the same
    milking: their k-th cow of a turn walks to stall k. For every turn and
    box, the team crop of that turn most like the box's cow gives a vote for
    stall k. Returns per box: the winning stall, its share of the votes and
    the turns voting, plus the vote table."""
    from .Identity import Parts3

    def Vec(B):
        A, R = Parts3(B)
        V = np.concatenate([A, R], 1)
        return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-8)

    Stamps = TeamStamps.sort_values("TimeSeconds").reset_index(drop=True)
    Stamps["ListTurn"] = np.r_[0, np.cumsum(np.diff(Stamps.TimeSeconds.to_numpy()) > GapSeconds)] + 1
    Stamps["Order"] = Stamps.groupby("ListTurn").cumcount() + 1
    Turns = (Report[(Report.Session == Session) & (Report.Side == Side)].groupby("Turn").TurnMinute.first()
             .sort_values().index.tolist())
    TurnOfList = {N + 1: T for N, T in enumerate(Turns)}
    TV = Vec(TeamBands)
    Votes = []
    for Meta in BoxMeta[BoxMeta.Side == Side].itertuples():
        Sel = BoxCrops_.TrackId.to_numpy() == Meta.TrackId
        if not Sel.any():
            continue
        Q = Vec(BoxBands[Sel]).mean(0)
        Q /= np.linalg.norm(Q) + 1e-8
        ListTurn = next((K for K, T in TurnOfList.items() if T == Meta.Turn), None)
        Same = Stamps[Stamps.ListTurn == ListTurn]
        Rows = np.flatnonzero(TeamCrops.TrackId.isin(Same.StampId).to_numpy())
        if not len(Rows):
            continue
        Score = TV[Rows] @ Q
        Best = TeamCrops.TrackId.iloc[Rows[int(np.argmax(Score))]]
        K = int(Same.Order[Same.StampId == Best].iloc[0])
        Sorted = np.sort(Score)[::-1]
        Votes.append({"Box": Meta.Box, "Turn": Meta.Turn, "BestOrder": K, "Score": round(float(Sorted[0]), 3),
                      "Margin": round(float(Sorted[0] - Sorted[1]), 3) if len(Sorted) > 1 else None})
    Votes = pd.DataFrame(Votes)
    if Votes.empty:
        return pd.DataFrame(columns=["Box", "Stall", "Share", "Turns"]), Votes
    Base = 0 if Side == "A" else 28
    Summary = (Votes.groupby("Box").BestOrder.agg(lambda S: S.value_counts().index[0]).rename("Stall").to_frame()
               .assign(Share=Votes.groupby("Box").BestOrder.agg(lambda S: round(S.value_counts().iloc[0] / len(S), 2)),
                       Turns=Votes.groupby("Box").size()))
    Summary["Stall"] = Summary.Stall + Base
    return Summary.reset_index(), Votes


def NameBoxCrops(BoxMeta, Report, Stalls) -> pd.DataFrame:
    """CowId per box track from the report: the cow in that turn's stall
    ``Stalls[box]``. Returns BoxMeta with Stall and CowId (None if that
    stall has no cow in the report)."""
    Out = BoxMeta.copy()
    Out["Stall"] = Out.Box.map(Stalls)
    Cow = Report.set_index(["Turn", "Stall"]).CowId
    Out["CowId"] = [Cow.get((T, S)) if pd.notna(S) else None for T, S in zip(Out.Turn, Out.Stall)]
    Out["CowId"] = Out.CowId.astype("Int64")
    return Out
