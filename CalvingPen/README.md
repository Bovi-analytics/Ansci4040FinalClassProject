# CalvingPen

Pipeline that identifies individual cows in calving-pen videos. It turns a
long recording into short, clean pictures of each cow and a numeric
"fingerprint" per picture, so the same cow can later be recognised in other
calving videos and in the milking-parlor videos (the other group's part).

It is built one step at a time on one reference recording before it runs on
the rest: `2026-09-26 00-00-00 Calving Pen 2.avi` (4 h 37 min), using the
window **03:35:11 to the end**, which contains one whole calving.

## How it works, in plain words

Each step is one function in `CalvingPipeline/` and one pair of notebooks
("a" = quick test on 4 minutes, "b" = the whole clip), so every step can be
rerun on its own and later on other videos / cows.

```
AVI video ─► 01 cut ─► 02 detect ─► 03 track ─► 04 crop + mask ─► 05 fingerprint ─► 06 pool ─► 07 recognise
             clip      YOLO boxes   SAM masks   cow pictures       384 numbers        all videos  which cow?
```

| Step | Function (file) | What it does | Model / tool | Why |
|---|---|---|---|---|
| 01 Prepare clip | `PrepareClips` (`VideoTools.py`) | Reads the video's details and copies the chosen time window into `ReferenceClip.mp4` | ffmpeg (stream copy, no re-encoding) | The full recording is hours long; we only need the part with the cow |
| 02 Detect | `DetectCows` (`Detect.py`) | In every sampled frame (2 per second), draws a **box** around each cow, with a confidence | **YOLO26n** (Ultralytics, trained on the COCO dataset; only its "cow" class) | Finds where the cows are, frame by frame |
| 03 Track | `TrackCows` (`Track.py`) | Starts from YOLO's boxes and follows each cow's **outline** frame by frame into **tracks**, in 2-minute chunks that carry the cow over from one to the next; resumable; `Half=True` for half precision (faster) | **SAM 2.1 Small, video mode** (Meta's Segment Anything 2.1) | Keeps following her while she lies down or strains, where YOLO loses her |
| 04 Crop + mask | `CropCows` (`Crop.py`) | Drops duplicate and too-short tracks; picks frames spread over each track (≥ 1 per 15 s); cuts the cow out and greys out everything that is not her | **SAM 2.1 Small, image mode** | Clean pictures of only the cow, from many angles |
| 05 Fingerprint | `EmbedCrops` (`Embed.py`) | Turns each picture into 384 numbers describing her coat pattern and shape | **DINOv3 ViT-S/16** (Meta, gated on Hugging Face; open **DINOv2-small** as fallback) | Pictures of the same cow get similar numbers; that is what recognition compares |
| 06 Pool | `BuildPool` (`Pool.py`) | Collects the fingerprints of all videos, labels every track with its cow (`Identities.csv` per video), and checks how well each crop finds its own cow elsewhere | none (reuses step 05) | The reference set to recognise cows against |
| 07 Re-ID | (planned) | For a new picture, finds the most similar pictures in the pool; "unknown" if nothing is close enough | | Answers "which cow is this?" |
| 08 Evaluation | (planned) | Accuracy, unknown-cow rejection, speed | | |
| All steps | `RunVideo` / `RunVideos` (`Pipeline.py`) | Runs 01–05 for one video, or for a list of videos (other cows) and then 06; same functions and folders as the step notebooks | (the models above) | Process new videos in one go once the settings are right |
| Baseline | `DetectAndTrack` (`Baselines/ByteTrack.py`) | The first tracker: YOLO boxes linked by position | YOLO26n + **ByteTrack** | Only to show why SAM is used (47 tracks vs. 1) |

None of the models were trained on our cows; all are used as downloaded.

## Glossary

| Term | Meaning |
|---|---|
| **Detection / box** | A rectangle the detector draws around something it thinks is a cow, with a **confidence** from 0 to 1 |
| **Track / TrackId** | One stretch of time in which the tracker followed the same animal from frame to frame. A TrackId is **not a cow**: with SAM (step 03) a new TrackId starts only when a 2-minute chunk cannot be joined to the previous one; with the old ByteTrack baseline a new one started whenever YOLO lost her for more than 10 s. One cow can still have several tracks |
| **Crop** | A picture cut out of a frame around one box |
| **Mask** | The outline of the animal inside the crop (from SAM); everything outside it is painted grey |
| **Embedding / fingerprint** | The 384 numbers a model computes from a crop |
| **Cosine similarity** | How alike two fingerprints are: about 1 = look the same, lower = look different |
| **Pool / gallery** | Fingerprints of cows whose identity we know (or have labelled locally) |
| **IdentityId** | The cow label a track gets in the pool, e.g. `Pen2Cow1` (pen, then the cows of that pen numbered in date order); set per track in the video's `Identities.csv`, remembered in `CowRegister.csv` |
| **Self-check** | Hide one track, find the closest crops among all the others: does it land on the same cow? (leave-one-track-out) |
| **Re-ID** | Re-identification: deciding which known cow a new crop shows |
| **AnimalId** | The farm's ID for a cow. Unknown for the reference cow, so she is labelled locally as `Pen2Cow1` |

## What we found on the reference clip

| Step | Result |
|---|---|
| 01 | The AVI header says 150 fps, but the real rate is **30 fps** (the recorder writes ~5 index entries per frame). The copied clip is 1:02:01, 1920×1080, 857 MB. About 93 % of consecutive frames are identical, so the camera updates the picture only ~2 times a second (hence 2 fps from step 02 on) |
| 02 (YOLO) | Image size matters: on 1080–1320 s (lying, straining) YOLO at its default size 640 found her in only **15 %** of frames, at **1024** in **86 %**. Whole hour at 640: cow in 47 % of frames, 513 s on a T4. The pipeline uses 1024 |
| Baseline (ByteTrack) | One cow in the pen, but **47 tracks**: YOLO loses her while she lies down or strains (630–2500 s), and sometimes puts a second, weaker box on her head or rear |
| 03 (SAM 2.1) | On 1080–1980 s, where ByteTrack broke up, SAM kept her as **one track for all 900 s**; YOLO agreed with SAM's box on **97 %** of frames. Test 1080–1320 s at 2 fps: one track for all 240 s, YOLO agrees 86 %, SAM alone 14 %, disagrees 0 % (ByteTrack: 3 tracks, cow in 14 % of frames). ~165 s per 2-minute chunk on a T4, so the hour takes ~75–90 min (half with 1 fps); a stopped run continues where it ended Full run: chunk 8 (14:00–16:00) was skipped because YOLO was never sure there and each chunk restarted from YOLO; now each chunk carries the cow over from the previous one |
| 04 (on the ByteTrack tracks; to redo on SAM) | 167 duplicate boxes removed; **14 of 40 tracks kept**; **306 crops, all the same cow**. SAM cuts her out cleanly. When she licks the calf, the calf can end up inside her mask (track 198) |
| 05 (on the ByteTrack tracks; to redo on SAM) | DINOv3 groups her crops by **pose**: lying crops look alike (0.76–0.86), standing / rear / after-birth crops look alike (0.74–0.84), but lying vs. standing drops to 0.57–0.62 although it is the same cow. So Re-ID must match each crop against her **closest** crops, not an average. Different cows need to score below ~0.55; that can only be checked with a second cow |

ByteTrack track timeline (clip seconds; add 03:35:11 for the time in the video):
T2 3–48 standing · T5 51–401 lying · T27 400–481 lying · T37 475–513 lying · T40 513–630 standing ·
T54 1081–1097 standing, rear · T57 1117–1194 lying · T125 1982–2003 lying · T156 2199–2263 lying ·
T169 2302–2409 lying · T186 2477–2513 standing, just after the birth · T198 2516–3256 licking the calf ·
T234 3265–3623 standing, rear · T253 3627–3714 standing, close to the camera.
The calf appears to be born around 04:15–04:16 video time.

## Run the pipeline on a new video (for the team)

Everything runs in **`PipelineSteps.ipynb`** (one cell per step), or `RunPipeline.ipynb` for several videos at once.
[Open PipelineSteps in Colab](https://colab.research.google.com/github/Bovi-analytics/Ansci4040FinalClassProject/blob/main/PipelineSteps.ipynb).

**What you need (once):**
1. Access to the Shared Drive **BeastsAndBytes** > `ANSC4040GroupProject` (ask the group).
2. A GPU runtime in Colab: **Runtime > Change runtime type > T4 GPU**.
3. A Hugging Face token for DINOv3 in Colab Secrets as `HF_TOKEN` ([steps below](#hugging-face-token-for-dinov3-step-05)).

**What you need per video:**

| Setting (cell 2) | What it is | Where to get it |
|---|---|---|
| `VideoFile` | the raw video's file name, e.g. `2026-09-26-CalvingPen3(1).avi` | cell 2 prints a table of the videos in `CalvingPenVideos ` (`HasOutputs` = someone already ran it). The notebook finds the file by name, also if it was moved inside `ANSC4040GroupProject` |
| `VideoStem` | the output folder name | leave `None` (= the file name without `.avi`). Only the reference video uses its old name `2026-09-26 00-00-00 Calving Pen 2` |
| `ClipStart`, `ClipEnd` | when the calving happens in the video (HH:MM:SS) | the group log, or `Timeline.jpg`: step 01 saves one picture every 15 min of the video before cutting |
| `Test` | `True` = 4 minutes from `TestStart`, `False` = the whole clip | run `True` first, then `False` |

**Order:** cells 1–2, then 3 (cut the clip), 4 (YOLO), 5 (SAM), 6 (crops), 7 (fingerprints), 8 (pool). Check each result
before the next (what to look for is in the notebook's last cell). A 1-hour clip takes ~2 h on a T4, mostly cell 5;
if Colab stops during cell 5, rerun it and it continues.

**Long recordings:** instead of `ClipStart` / `ClipEnd`, write `ClipStart="Auto"`. Step 01 then lets YOLO scan the whole raw video
(one key frame every 30 s, a few minutes), finds when the cow is in view, and picks up to 3 windows of 10 minutes spread over the
recording (`<video>/Scan/CowTimeline.png`, `Windows.csv`). Each window is run as its own folder (`CalvingPen3Nov11Cow1Win1`, `Win2`, ...);
tracking 3 windows takes ~40 min instead of ~6 h for a whole 4.5 h recording. `Videos = AllRawVideos()` in `PipelineSteps` does this for
every readable raw video (copies, ROI clips and broken shortcuts left out). Windows of the same pen and day get the same cow label
until relabelled; a recording can hold different cows over time, so check the labels against the calving records.

**Splitting the work:** teammates can run `PipelineSteps` (with `Test = False`) only up to **cell 6 (step 04)** for their videos and check `Step04bCropFull/Sheets/Overview.jpg`. One person then runs **`Step05bEmbedFull`** with `VideoStems = "AllNew"`: it fingerprints every video folder that has step 04 crops but no up-to-date fingerprints yet, skips crops that did not come from SAM 2.1 tracks, and has no DINOv2 fallback (so models never mix). Then **`Step06bPoolFull`** pools all of them. Both notebooks print a status table per video: SAM tracks, crops and where they came from, DINOv3 fingerprints up to date, in the pool.

**Rules:** one person per video (tell the group which one you run); only one person runs the pool (cell 8), after the
videos are finished; nobody edits `CalvingPipeline/*.py` in Colab (changes go through GitHub).

**If something is not found:**

| Message | Fix |
|---|---|
| `No video called '…'` | the file name in `VideoFile` is wrong: copy it from the table in cell 2 |
| `… does not exist. Is Drive mounted, and was the folder renamed?` | a Drive folder was renamed: fix the three lines in `CalvingPipeline/Paths.py` (via GitHub) |
| `Run step 0x first` / missing `Detections.csv`, `Tracks.csv`, `Crops.csv` | run the cells in order, with the same `Test` setting |
| `HF_TOKEN: not set` | add the token to Colab Secrets (below) and turn on notebook access |
| Old code after an update | **Runtime > Disconnect and delete runtime**, then run again from cell 1 |

## Video names

The calving videos get one PascalCase name pattern with **`RenameCalvingVideos.ipynb`** (run once, by one person, while nobody runs the pipeline):
`CalvingPen<pen><Mon><day>Cow<n>[ROI]` (no year; the number in brackets is the cow), e.g. `2026-11-11 00-00-00 Calving Pen 3 (2).avi` → `CalvingPen3Nov11Cow2.avi`,
`2026-09-26-CalvingPen3(1)_ROI_01-42-00_to_01-57-00_2FPS.avi` → `CalvingPen3Sep26Cow1ROI.avi`. The output folders in `CalvingPenPipelineOutputs` are renamed the same way (`2026-09-26 00-00-00 Calving Pen 2` → `CalvingPen2Sep26Cow1`).
Only video files in `CalvingPenVideos ` and `CalvingPenPipeline` are renamed; the notebook previews first, logs every rename in
`CalvingPenPipelineOutputs/RenameLog.csv` and can undo it. The pipeline still finds a video by its old name through that log.
The cow is not in the file name: cows are labelled per pen, in date order: `Pen1Cow1`, `Pen1Cow2`, `Pen2Cow1`, ... (see step 06 / `Identities.csv`).
Use the new name without `.avi` as `VideoStem` for videos run from now on.

## Milking-parlor test

`ParlorTest.ipynb` runs the calving steps (01 cut, 02 YOLO, 03 SAM, 04 crops) on one entry-parlor video
(`EntryParlorVideos/...`), after a **first look** (`Parlor.FirstLook`: video details and sample frames with
YOLO's boxes). It uses YOLO26m (crowded scene) and 5 fps (cows walk in fast), and writes to
`ParlorPipelineOutputs/<video>/`. Cow IDs come later from the parlor stall list (BoviSync), matched by stall position.

## Re-ID (design v2: `reid-pipeline-design.md`)

`ReidValidation.ipynb` runs the new re-ID pipeline (code in `CalvingPipeline/Reid/`). **The tracker only follows, it never names**: YOLO26n + ByteTrack give anonymous track pieces (one cow can have hundreds), and an offline identity layer names every piece, or says "?" when unsure.

1. **Track + crops** (`Segments.TrackAndCrop`):
   - one pass per video at 5 fps;
   - times come from the AVI chunks (`Frames.py`, PyAV), never from the broken container timestamps, and reading stops at the last real picture;
   - every 15 s, SAM 2.1 masks every boxed cow and the masked cow is saved as a **canonical crop**: background flat, body turned upright, contrast stretched, 224 × 224.
2. **Fingerprints** (`Bands.EmbedBands`): DINOv3 ViT-S/16 on 8 bands per crop (the whole crop and its 3 thirds, each also turned 180°).
3. **Pen area** (`PenArea.py`): each camera also sees the next pens (cows behind the front gate, far back, and the group pen on the right). Only crops whose box bottom is on the pen floor are kept. In Pen3Sep26 that left out 652 of 960 crops in part 1 and 356 of 386 in part 2, which caused most of the wrong groups. There is one polygon per camera view in `PenAreas` (the cameras moved between September and November). Only Pen 3 on 26 Sep is drawn so far; check it with `DrawPenArea` (`<part>/PenArea.jpg`).
4. **Labelling** (`Labels.py`):
   - a contact sheet per track, plus suggested groups (alike tracks never seen together);
   - a person fills `Labels.csv` (cow A, B, …; `new`; `X`).
5. **Naming** (`Identity.NameTracks`):
   - the crops are gated first: size, touching another cow, two cows in one mask, coloured (staff);
   - every 3 min each live track is scored per cow: the mean of its 5 best matches to that cow's labelled crops. Labelled gallery crops count 0.6 and the video's own confidently named crops (from at least 30 min earlier) count 0.4;
   - one joint assignment means two tracks seen together never share a cow;
   - a name only changes on a clear margin, and holds for the whole track;
   - "?" when unsure, "new" below the threshold.
6. **Validation v1** (`Validate.py`):
   - Pen 3, 26 Sep: part 1 (`CalvingPen3Sep26Cow1.avi`) is the labelled gallery, part 2 (`CalvingPen3Sep26Cow2.avi`) is the test;
   - the settings are tuned on part 1 only and frozen (`Tuned.json`);
   - scores are in cow-minutes, with the first 10 min of part 2 apart.

Outputs: `ReidPipelineOutputs/<Run>/`.

Ported from [Sonam525/Re-id-for-tracking](https://github.com/Sonam525/Re-id-for-tracking) (MIT, `Reid/NOTICE.md`), with one fix: the source's canonical crop turned the cow the wrong way. A cow at 30° stayed tilted and one at 135° came out lying; ours is upright at any angle.

The design notes that `CowN` in the file names is probably the **part number** of a day's export, not a cow. If so, the old pool's labels (Cow1 = the file's cow) are not identities. The re-ID pipeline uses only human labels.

## Real farm IDs: parlor pool → calving pens

`ReidParlorCalving.ipynb` (code: `CalvingPipeline/Reid/ParlorIds.py`) names cows with their **farm ID**, without labelling by hand.

1. **Parlor clock** (`PartOffsets`): the entry-parlor camera records all the time and cuts a file every 8 h. So part 1 = 00:00–08:00, part 2 = 08:00–16:00, part 3 = 16:00–24:00, and each milking of the BoviSync parlor report (`Nov17Parlor.xlsx`) falls in one part. `Parlor/<video>Milkings.jpg` shows a picture from the middle of each milking to check it. (Matching busy minutes to milkings, `AlignClock`, does not work here: 900 pictures every minute, day and night.)
2. **Parlor crops with farm IDs** (`ParlorStamps.py`, the default). No detector finds the cows in the fisheye parlor view (tested: YOLO26m/s, YOLO-World, YOLOE found 0–1 of ~10 cows per picture). Instead:
   - the parlor group (`ParlorIDMatch/TimeSecond.xlsx`) timed by hand the second each cow walks into the right side in milking 1 of Nov 17 (113 cows, 4 turns of 28);
   - their turns line up with the report's side-A turns (stalls 1–28), and the *k*-th cow in = stall *k*, so 72 times get a farm ID (3 of them calved on Nov 11–12; the other 9 were on the left side, which needs the same list);
   - at each time, SAM 2.1 cuts out the cow under `StampPoint` (chosen once from `StampCheck.jpg`), then DINOv3 bands.
   The tracking route (YOLO26m + ByteTrack) is kept for cameras where YOLO works.
   - **Default now: the parlor group's own named crops** (`ParlorSource = "Team"`, `ParlorStamps.TeamPool`): their `Nov17M1CropCowTeamVaca.zip` (one cut-out per timed cow: the whole back from above) with their IDs from `CleanedNov17MilkingRight.xlsx`. Their IDs and ours from the stalls agree on all 72 cows. Their crops are put in the same canonical form as the calving crops before the DINOv3 bands. Our own motion cut-outs were tested first: crops of one cow 1 s apart matched each other only 7 % of the time (pieces of a walking cow at 352 x 240), so theirs are used.
3. **Naming parlor cows** (`NameParlor`):
   - a *turn* = one side of the parlor filling up (its cows share one attach minute in the report);
   - every cow is milked 3 times a day with different neighbours;
   - per cow, the code picks one track per milking that holds her (by turn and side of the picture) and that look most alike. She is named only if that choice clearly beats the others;
   - which picture side holds stalls 1–28 is found by trying both.
   Check `Names/Cows/<CowId>.jpg` (one row per milking).
4. **One milking is enough** (`RankCalvedCows`, the default: `Milkings = [2]`, midday):
   - for each calving-pen cow, every cow that calved within a day of the video is scored by the most alike parlor track that could be her (her stall side of the picture, her turn's time);
   - the top one is her likely farm ID, and the chance level is 1 / the number of calved cows milked then;
   - two calved cows in the same turn on the same side tie (Margin 0); a second milking separates them;
   - which side of the picture holds stalls 1–28 is chosen once for all videos (the clearer answers);
   - dry run on simulated cows with the real report: 4 of 4 right, 1 of them a tie.
5. **Hub correction** (`HubStats`, `HubCorrection = True`): every parlor cow's score is z-scored over all calving crops, so a few generic-looking parlor crops no longer win for every video. On the Nov 11-12 calving crops vs the team's parlor pool: top cows went from 6 to 10 different ones over 11 videos, and one video (Pen 3, Nov 12, Cow5 Win2) matched 24292, who calved on Nov 13 (rank 1; rank 5 and 11 in the other two Pen 3 Nov 12 windows). Over all videos this is not better than chance (p = 0.18), so 24292 is a candidate to check by ear tag, not a result.
6. **Stall crops** (cell 4b, `ParlorStamps.BoxCrops`, `UseStallCrops = True`): the cows standing in the stalls nearest the camera, cut out by SAM in boxes (`StallBoxes`) 1-4 min after each turn's attach time. No detector and no hand timing, so every turn of a milking gives named crops. Which stall a box is: `CalibrateBoxes` votes with the parlor group's crops of the same turns (the k-th cow in = stall k), or `StallNumbers` by hand; then each crop gets the report's cow of that turn and stall (`NameBoxCrops`). The named stall crops are added to the parlor pool. Left-side boxes need a hand stall number (no hand-timed list there yet).
7. **Calving re-ID check** (cell 9, `Reid/Evaluate.py`): the positive control. Windows of the same pen and day show the same calving cow hours apart; each crop's most alike crop from another window is checked. On the Nov 11-12 + Sep 26 calving crops (14 windows, 6 cows, 698 crops): **74 % same cow vs 14 % chance**, AUC 0.73; with only the same camera's other day as competitor: Pen 2 67 % vs 38 % (96 % vs 57 % when both windows have the same crop format), Pen 3 73 % vs 48 %. The parlor crops on the same test: AUC 0.57 (walking in) and 0.66 (standing). Figure: `Names/CalvingSameVsDifferent.png` on the Drive (cell 9). So re-ID works in the 1920 x 1080 calving pens; the 352 x 240 parlor video is what fails. Caveat: same-day windows also share the day's light, which can help.
8. **Calving pens with 2+ milkings** (`MatchCalving`): the busiest 15-min windows of the Nov 11–12 calving videos are named against the parlor pool. The score is the share of crops whose best cow calved within a day of the video (`Nov11To15Calvings.xlsx`), next to the chance level.

9. **Compare pools** (cell 10): the merge above, run once per parlor pool against the same calving crops: the parlor group's crops (`Parlor/Team`), our walking-in crops (`Parlor/Stamps`, needs one run with `ParlorSource = "Stamps"`, cells 2, 4, 6) and our stall crops (`Parlor/Stalls`). Per pool: where the cow that calved ranks among the pool's cows (`MeanRank` vs `ChanceMeanRank`), how often she is in the top 5, and `p` (random ranking, 5,000 times). Pools with 2+ crops per cow also get the parlor check (is a crop's most alike crop the same cow?). Writes `Names/PoolCompare.csv`, `Names/PoolCompareWindows.csv` and `Names/ParlorSameVsDifferent.png`.

10. **Look at a match by eye** (cell 11): for one pen and day (`CheckPenDay`), one picture (`Names/Check<PenDay>.jpg`) with a row per calving window (its cow's crops and one calving video picture) and a row per candidate cow and pool (her parlor crops and the parlor picture at her time, her box drawn). The same cow has the same black-and-white patches in every row; the h:mm:ss under each picture is where to look in the video for her ear tag.

### Calving-pen embed pools (`CalvingPoolMatch.ipynb`)

The other direction, with the parlor group's crops only. Method only: no farm IDs and no calving list are used.
1. **One embed pool per calving cow**: one calving window = one cow (its largest track); windows are never mixed. The pools are built by `CalvingEmbedPools.ipynb`: the team's YOLO + SAM crops (`Step04bCropFull`, e.g. Oct 29, Sep 26) are fingerprinted, videos with no crops yet are tracked first (`RunTracking = True`, ~20 min per window); `EmbedPools.csv` lists every pool. This notebook only matches and uses every pool in `Calving/`.
2. **Queries**: the parlor group's crops only, one embedding per image, from one or both sides (`ParlorSide`): right `Nov17M1CowCropMulti` (5 images per cow, 0.5 s apart, `crop_mapping_catalog.xlsx`, `ParlorStamps.TeamMultiPool`) and left `Nov17M1CowCropLeft` (1-3 hand-picked images per cow; whose each second is: `TimeSecondLeft.xlsx`, `CowOrderFixed`). `"Both"` (default) matches both sides together, parlor cows labelled R1.. and L1.., results in `CalvingPools/Both/`; `"Right"` / `"Left"` one side (`CalvingPools/`, `CalvingPools/Left/`). `ParlorSource = "Single"` uses their one-per-cow zip (right only). Their images get our DINOv3 bands; their own `SharedEmbeddingPoolRight.npz` is DINOv2 (one vector per image), so it cannot be compared with the calving pools. Our own parlor crops are left out.
3. **Clearest images** (cell 4b): cows walk in 1-2 s apart, so the parlor group's +-1 s images overlap: each image belongs only to the cow whose timed second is nearest, and a picture identical to another cow's (cosine > 0.995) is kept only for the nearer cow. Then per parlor cow her clearest image (biggest cow x most black-and-white contrast; images under half her biggest cow area or with a mean grey level under 50 are dropped first); per calving cow up to 8 clear views that differ most from each other (different angles), picked from her clearest crops.
4. **Cosine similarity** of each parlor cow's image with each calving cow's views (body thirds, also turned 180 deg). Score = her best cosine over those views (the angle that fits best); TopK (mean of the 5 highest cosines over all her crops) beside it. Only cosine is used: no AUC, p-value or calving check.
5. **Second version, side by side** (cell 4c): the same parlor images and calving views fingerprinted again with `EmbedBands(..., Look=...)`: greyscale with contrast stretched (camera colour and lighting no longer count), and the calving crops first shrunk to 100 px on the longest side and blown back up (parlor sharpness; `Bands.ApplyLook`). Saved as `BandsGreyLowRes.npz` / `BandsGrey.npz` next to `Bands.npz`, which is kept. Cell 5 scores both versions; the new one's files go to `CalvingPools/GreyLowRes/` with `SideBySide.csv` (both versions per parlor cow) and `SideBySide.jpg`.
6. **Explain**: cell 7 shows every calving cow's views as a table of cosines against her most and least alike parlor cows; cell 8 turns any `Bands.npz` into a readable table (`BandsTable.csv`).

Outputs in `ReidPipelineOutputs/<Run>/CalvingPools/`: `Cosine.csv` (chosen parlor images x every calving crop), `ScoreViews.csv`, `ScoreTopK.csv`, `BestPerParlorCow.csv`, `Matches.jpg`, `ExplainAll.csv`, `Explain<cow>.jpg`.

### Functions used in ReidParlorCalving.ipynb

All in `CalvingPipeline/`; the full description is in each function's docstring.

| Function | File | Cell | What it does |
|---|---|---|---|
| `FindVideo`, `BoviSyncDir`, `GroupDir`, `ReidOutputRoot` | `Paths.py` | 1 | Where videos, BoviSync files and outputs are on the Shared Drive. |
| `LocalCopy` | `Reid/Frames.py` | 3, 5 | Copies a video to the Colab disk once (reading from Drive is slow). |
| `HeaderFps` | `Reid/Frames.py` | 3, 5 | Frame rate written in the video file. |
| `AviActivity` | `AviFrames.py` | 3, 5 | Real (changing) frames per minute of a recording. |
| `ReadParlorReport` | `Reid/ParlorIds.py` | 2 | BoviSync parlor report → one row per milking: cow, attach time, stall, side, session, turn. |
| `ReadCalvings` | `Reid/ParlorIds.py` | 2 | BoviSync calving list → cow and calving date. |
| `RecordedMinutes` | `Reid/ParlorIds.py` | 3 | Length of a parlor recording in minutes. |
| `PartOffsets` | `Reid/ParlorIds.py` | 3 | Clock time each 8-h part of the parlor video starts (00:00, 08:00, 16:00). |
| `SessionWindows` | `Reid/ParlorIds.py` | 3 | Where each milking falls inside a parlor video. |
| `MilkingFrames` | `Reid/ParlorIds.py` | 3 | One picture per milking, to check the clock by eye. |
| `TeamPool` | `Reid/ParlorStamps.py` | 4 | The parlor group's crops (zip) + their order sheet → a named parlor pool in our crop format. |
| `ReadStamps` | `Reid/ParlorStamps.py` | 4 | The hand-timed list: the second each cow walks in; adds turn and order. |
| `LabelStamps` | `Reid/ParlorStamps.py` | 4 | Farm ID per timed cow: the k-th cow of a turn = stall k in the report. |
| `StampCheck` | `Reid/ParlorStamps.py` | 4 | Pictures around the first timed cows, to choose where to cut. |
| `CropStamps` | `Reid/ParlorStamps.py` | 4 | SAM cuts out each timed cow 1, 2 and 3 s after her time (our walking-in pool). |
| `StampSheet` | `Reid/ParlorStamps.py` | 4 | Sheet of those crops with stall and farm ID, to check by eye. |
| `BoxCheck` | `Reid/ParlorStamps.py` | 4b | One picture per turn with the stall boxes drawn. |
| `BoxCrops` | `Reid/ParlorStamps.py` | 4b | SAM cuts out the cow standing in each stall box 1–4 min after attach (our stall pool). |
| `TrackAndCrop` | `Reid/Segments.py` | 4, 5 | YOLO + ByteTrack + SAM: tracks and cuts out every cow of a video (only when not using existing crops). |
| `ImportOldCrops` | `Reid/ParlorIds.py` | 5 | Reuses the calving crops the step pipeline already made, without tracking again. |
| `ActiveWindows` | `Reid/ParlorIds.py` | 5 | The busiest 15-min windows of a calving video. |
| `EmbedBands` | `Reid/Bands.py` | 6 | DINOv3 fingerprint of every crop: 8 bands × 384 numbers → `Bands.npz`. |
| `LoadBands` | `Reid/Bands.py` | 7 | Reads a folder's crops and fingerprints, rows aligned. |
| `LoadMany` | `Reid/ParlorIds.py` | 7, 10 | Several folders' crops and fingerprints as one table, with unique track numbers. |
| `CalibrateBoxes` | `Reid/ParlorStamps.py` | 7 | Which stall each box is, voted by the parlor group's crops of the same turns. |
| `NameBoxCrops` | `Reid/ParlorStamps.py` | 7 | Farm ID per stall crop: the report's cow of that turn and stall. |
| `NameParlor` | `Reid/ParlorIds.py` | 7 | With 2+ milkings: names parlor tracks by finding the same cow in each milking. |
| `CowSheets` | `Reid/ParlorIds.py` | 7 | One picture per named cow, one row per milking, to check by eye. |
| `PenAreaFor` | `Reid/PenArea.py` | 8–10 | Pen outline of a calving camera; cows outside it (next pens) are dropped. |
| `LoadVideo` | `Reid/Validate.py` | 8–10 | A calving folder's usable crops and fingerprints. |
| `CropScores` | `Reid/Identity.py` | 8, 10 | Each crop vs each pool cow: mean of her 5 most alike crops (or fewer if she has fewer). |
| `HubStats` | `Reid/ParlorIds.py` | 8 | Each parlor cow's average score over all calving crops (the hub correction). |
| `MatchCalving` | `Reid/ParlorIds.py` | 8 | **The merge**: ranks the parlor cows for each calving track; where the calved cow lands. |
| `RankCalvedCows` | `Reid/ParlorIds.py` | 8 | The merge when there is no named pool: scores only the cows that calved. |
| `PenCow`, `PenDay` | `Reid/Evaluate.py` | 9 | The window's cow (largest track) and its pen + day label. |
| `CrossWindowReid` | `Reid/Evaluate.py` | 9 | Calving check: is each crop's most alike crop in another window the same cow? |
| `Vectors`, `SameVsDifferent` | `Reid/Evaluate.py` | 9, 10 | Fingerprint as one vector; same-cow and different-cow similarities. |
| `SimilarityFigure` | `Reid/Evaluate.py` | 9, 10 | Same-cow vs different-cow histograms. |
| `SampleRow`, `ContextFrames`, `MatchSheet` | `Reid/Evaluate.py` | 11 | Crops spread over time, the whole video picture at a crop's time, and the check picture. |

12 of the 15 cows that calved on Nov 11–12 are milked at least twice on Nov 17, so they can be in the pool. A dry run on simulated cows with the real report named 73 parlor cows with no errors. It has not run on video yet.

## Masking people (privacy)

`MaskPeople.ipynb` (all videos) and `MaskPeoplePart1-4.ipynb` (a quarter each, to run in parallel) make a copy of **every video on the group drive with every person blacked out**, in `MaskedVideos/` (same folders as the originals). Students and AI tools should get only these copies. Code: `CalvingPipeline/Privacy.py`.

| What | How | Why |
|---|---|---|
| Find people | **YOLO26s**, COCO class 0 "person", size 1024, confidence 0.15, on **every** frame written | A miss shows a person; a false alarm only hides a bit of pen |
| Cover them | Black box 15 % larger than the person (more above, for the head), held 0.5 s before and after | Covers frames where YOLO briefly loses someone |
| Write | H.264 MP4 at 5 fps (the cameras change the picture ~2 times a second), read with the AVI chunk reader | Normal, playable files without the fake 24–80 h headers |
| Resume | Saved every 30 min of video; done videos are skipped | Colab disconnects |
| Check | `MaskedVideos/Logs/<folder>/<video>/MaskCheck.jpg` (masked frames at each new person and every 15 min), `PeopleBoxes.csv`, `Run.json` | A person confirms nobody was missed before sharing |

**On a laptop** (videos already downloaded; a Mac uses its GPU): from the repo folder,

```bash
python3 -m venv .venv && .venv/bin/pip install -q -r CalvingPen/requirements.txt
cd CalvingPen && ../.venv/bin/python -m CalvingPipeline.Privacy ~/Downloads/CalvingPen3Sep26Cow2.avi --minutes 30
```

Writes `~/MaskedVideos/<video>.mp4` and `~/MaskedVideos/Logs/<video>/MaskCheck.jpg` (`--out` for another folder, no `--minutes` for the whole video, several videos at once are fine). On an M-series Mac: about 0.4 min per minute of video with YOLO26s. Videos and weights are in `.gitignore`: never commit them.

Limits: YOLO can miss a person who is mostly hidden, tiny, or in dark night footage, so check the sheets. Masking only helps if students cannot open the original folders (Drive sharing is set by hand). The pipeline outputs made from the originals (crops, sheets, previews, first/last frames) can also show people.

## Hugging Face token for DINOv3 (step 05)

Step 05 uses **DINOv3**, which Meta shares on Hugging Face only after you accept its license. Each person who runs step 05 (in `Step05*`, `PipelineSteps` or `RunPipeline`) needs their own free token, set up once:

1. **Make a Hugging Face account:** <https://huggingface.co/join> (your Cornell email is fine).
2. **Ask for access to the model:** open <https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m>, log in, fill in the short form and accept the license. Approval can take from minutes to a day; the page then says you have access.
3. **Create a token:** <https://huggingface.co/settings/tokens> > **Create new token** > token type **Read** > give it a name (e.g. `Colab`) > **Create token**, then copy it (it starts with `hf_`). It is shown only once; if lost, create a new one.
4. **Add it to Colab as a secret:** in the notebook, click the **key icon (Secrets)** in the left sidebar > **Add new secret** > Name `HF_TOKEN` (exactly this), Value = the token > switch **Notebook access** on. Colab keeps it for your account, so every notebook can use it.
5. **Check:** run the notebook's first cell; it prints `HF_TOKEN: found`. After step 05, `Model.txt` in the output folder should say `facebook/dinov3-vits16-pretrain-lvd1689m`.

**Never** paste the token into a notebook cell, a chat, or GitHub: anyone with it can use your account. If it leaks, delete it at <https://huggingface.co/settings/tokens> and create a new one.

Without a token (or before access is approved) step 05 falls back to the open **DINOv2-small** and says so. Its fingerprints are **not comparable** with DINOv3's, so step 06 stops with an error if videos were fingerprinted with different models: all videos in one pool must use the same model (rerun step 05 for the odd ones).

## Where things live

| What | Where |
|---|---|
| Pipeline code (`CalvingPipeline/*.py`) | this repo |
| Notebooks (`Step*.ipynb`, `BaselineByteTrack.ipynb`) | repo root, saved **without outputs**. Open them in Colab from GitHub; save your run with File > Save a copy in Drive, never back to GitHub |
| Videos, clips, previews, CSVs | Google Drive, never committed |

Each notebook clones this repo in its first cell and imports `CalvingPipeline`.

Outputs go to the group's Shared Drive, `ANSC4040GroupProject/CalvingPenPipelineOutputs/`
(set once in `CalvingPipeline/Paths.py`), one folder per video, one subfolder per step.
The folder is shared, so one person runs a given step at a time:

```
<video name>/
├── ReferenceClip.mp4, Probe.json          01
├── Step02aDetectTest/, Step02bDetectFull/ 02: Detections.csv, DetectionSummary.csv, Detect.json, PreviewDetections.mp4
├── Step03aTrackTest/,  Step03bTrackFull/  03: Tracks.csv, TrackSummary.csv, Comparison.csv, PreviewTracks.mp4, Chunks/
├── Step04aCropTest/,   Step04bCropFull/   04: KeptTracks.csv, Crops.csv, Crops/, Sheets/
├── Step05aEmbedTest/,  Step05bEmbedFull/  05: Embeddings.npy, EmbeddingIndex.csv, TrackSimilarity.csv/.png
├── BaselineByteTrack/                     baseline: Tracks.csv, TrackSummary.csv, PreviewTracks.mp4
└── Identities.csv                         06 input: which cow each track is (edit by hand; never overwritten)
PoolTest/, Pool/                           06 (next to the video folders): PoolEmbeddings.npy, PoolIndex.csv,
                                           PoolSummary.csv, SelfCheck.csv/.png
```

Folders from the first version (`Step02aTest`, `Step02bFull`, `Step02cSam2`, `Step02dSam2Full`,
`Step03aTest`, `Step03bFull`, `Step04aTest`, `Step04bFull`) are no longer used: rename
`Step02bFull` to `BaselineByteTrack` and move the rest into an `Old/` folder.

## Notebooks

"a" notebooks run on 1080–1320 s (4 minutes); "b" notebooks run the whole clip. Run "a" first after changing settings. Each "a" reads the previous "a", each "b" the previous "b".

| Step | Notebook | Runtime | Status |
|---|---|---|---|
| 01 | `Step01PrepareClip.ipynb` | CPU, a few min | done |
| 02 | `Step02aDetectTest.ipynb` / `Step02bDetectFull.ipynb` | T4, ~1 min / ~10–15 min | rerun at image size 1024 |
| 03 | `Step03aTrackTest.ipynb` / `Step03bTrackFull.ipynb` (resumable) | T4, ~5 min / ~75–90 min | to run |
| 04 | `Step04aCropTest.ipynb` / `Step04bCropFull.ipynb` | T4, ~1 min / ~10 min | to run |
| 05 | `Step05aEmbedTest.ipynb` / `Step05bEmbedFull.ipynb` | T4, <1 min / ~2 min | to run |
| 06 | `Step06aPoolTest.ipynb` / `Step06bPoolFull.ipynb` | CPU, seconds | to run (delete `Identities.csv` once first) |
| - | `BaselineByteTrack.ipynb`: the old tracker, for comparison only | T4, ~20 min | done |
| 01–06 | `PipelineSteps.ipynb`: **all steps in one notebook**, one cell per step, for a **list of videos** (each cell runs its step for every video; finished steps are skipped, so a rerun after a disconnect continues) | T4 | ready |
| 01–06 | `RunPipeline.ipynb`: all steps for a list of videos, then the pool | T4, ~1.5–2 h per hour of video | ready |
| Re-ID | `ReidValidation.ipynb`: track + canonical crops, 8-band fingerprints, labelling sheets, identity layer, validation v1 (see *Re-ID* above) | T4, ~1–2 h per part + labelling | ready, not run yet |
| Farm IDs | `ReidParlorCalving.ipynb`: parlor pool named from the BoviSync parlor report, then calving-pen cows named against it (see *Real farm IDs* above) | T4, ~1 h per milking + ~20 min per calving window | ready, not run yet |
| Farm IDs, split | `ReidParlorCalvingPart1-4.ipynb`: the same notebook with `Part = 1..4`; each runs cells 1, 2, 5, 6 for a quarter of the 12 Nov 11-12 calving videos (whole recording, 1 frame/s, YOLO26s). Then one person runs cells 3, 4, 7, 8 of the main notebook | T4: ~30-45 min per part; CPU: several hours | ready |
| Calving pools | `CalvingPoolMatch.ipynb`: one embed pool per calving cow, queried with the parlor group's crops; best calving cow per parlor crop (see *Calving-pen embed pools* above) | CPU, minutes (reuses `ReidParlorCalving` crops and fingerprints) | ready, not run yet |
| Privacy | `MaskPeople.ipynb`, `MaskPeoplePart1-4.ipynb`: every video on the drive with people blacked out, into `MaskedVideos/` (see *Masking people* above) | T4, ~1–2 h per 4-hour video (estimate) | ready, not run yet |

## Conventions

- PascalCase for files, folders, functions and variables.
- Never load a whole video into memory; seek or stream.
- Test on a short piece ("a" notebooks) before full recordings.
- Every step overwrites its own output folder for that video; edit the settings cell and rerun instead of adding cells.
  Only exceptions: step 03 continues a run that **stopped part-way** (same settings, same step 02 boxes), and `Identities.csv` (hand-made labels) is never overwritten.
- No videos, weights or tokens in git. The Hugging Face token goes in Colab Secrets as `HF_TOKEN` (see the token section above).

## Known issues

- One cow can still become several tracks (see the glossary); Re-ID, not the tracker, decides which tracks are the same cow.
- SAM 2.1 tracking needs ~1.5 h of T4 time for the hour at 2 fps; it saves each chunk, so the run can be split over several sessions or accounts.
- SAM could drift onto the calf or the floor; check `YoloDisagrees` in `TrackSummary.csv` and the preview.
- A calf touching the cow (e.g. being licked) can end up inside her SAM mask (step 04).
- The fingerprint depends strongly on pose (standing vs. lying); see the step 05 result above.
- The reference clip has one cow, so Re-ID needs crops from other videos (or the milking-parlor group) to tell cows apart.
- The cow's AnimalId is unknown; she is labelled locally (`Pen2Cow1`) until it can be linked.
- The raw videos were renamed on Drive (Nov 2026); step 01's `VideoPath` must be set to the new name before preparing a new clip.
