# MilkingParlor

Pipeline that identifies individual cows in milking-parlor videos. It turns a long recording into short, clean pictures of each cow and a numeric "fingerprint" per picture, so the same cow can later be recognised in other milking-parlor videos and in the calving-pen videos (the other group's part).

## How it works, in plain words

```text
AVI video ─► 01 inspect ─► 02 ROI ─► 03 sample ─► 04 segment + crop ─► 05 label ─► 06 fingerprint ─► 07 pool
               frames       cow box    timestamps    cow pictures       Cow IDs     384 numbers     all crops
```

| **Step** | **Function / workflow** | **What it does** | **Model / tool** | **Why** |
|---|---|---|---|---|
| 01 Inspect video | Frame inspection / preview | Looks at frames from the video to determine where the cow is located, what she looks like, and which timestamps would provide useful views | Video frame extraction / preview | Helps choose an appropriate ROI and timestamps for processing |
| 02 Select ROI | `roi` | Manually draws a rectangular region around the entire cow, keeping the box as tight as possible while avoiding unnecessary background and noise | Manually selected ROI | Gives SAM a defined region to focus on instead of the entire frame |
| 03 Select frames | `frame_seconds` / `selected_times` | Initially selects frames manually at specific timestamps. Later, the code samples every second within specified ranges, and good frames are selected from the automated output after reviewing the results | Timestamp selection / frame extraction | Captures useful views of the cow while avoiding unnecessary or poor-quality frames |
| 04 Segment + crop | SAM on selected frames | Uses the ROI to segment the cow from each selected frame, removes the background (black mask), and crops the image tightly around the cow. Each crop is saved in `cow_image_pool` and displayed for inspection | **SAM (Segment Anything Model)** | Produces clean images of individual cows while removing distracting background information |
| 05 Label | Cow ID labeling | Sorts the selected timestamps and their corresponding labels. Each image is assigned a sequential identity such as `Cow 1`, `Cow 2`, `Cow 3`, etc., based on which cow was present and what her coat pattern looked like | Manual visual identification | Connects each crop to a cow identity so the images can be used for matching later |
| 06 Fingerprint | Embedding extraction | Converts every cropped cow image in `cow_image_pool` into a numeric embedding vector. Saves the embeddings along with the video path, timestamp, and `cow_id` in a matching list | Image embedding model | Converts visual characteristics into numbers that can be compared to identify similar cows |
| 07 Build pool | `embedding_pool` | Collects the embedding vector for each cropped cow image and stores the embeddings in a dictionary called `embedding_pool` | Reuses Step 06 embeddings | Builds a candidate pool of cow fingerprints that can be compared against future videos |
| 08 Re-ID | (planned) | Compares a new cow crop against the embedding pool to find the most similar cow fingerprints and identify the cow, or return unknown if there is no reliable match | Embedding similarity | Answers "which cow is this?" across milking-parlor and calving-pen videos |
| 09 Evaluation | (planned) | Tests identification accuracy, similarity between images of the same cow, rejection of unknown cows, and processing performance | Matching / evaluation metrics | Determines how well the system recognizes individual cows |

## Frame selection workflow

Frame selection was completed in multiple stages, combining manual selection with automated sampling.

### 1. Initial manual selection (approximately 333–343 seconds)

The first frames were selected manually to test the ROI and SAM segmentation process.

- `frame_seconds = [334, 337, 339.95, 342.95]` — four manually selected timestamps.
- `roi = [245, 30, 310, 160]` — a manually drawn bounding box around the cow.
- The ROI preview was checked around 333 seconds to confirm that the box fit the cow.
- SAM was then run on the selected frames using the ROI.

This initial stage was used to check whether the ROI was positioned correctly and whether SAM could segment the cow accurately.

### 2. Automated sampling (280–319 seconds)

After testing the manual approach, frame sampling was automated.

- `range(280, 290)` — sampled every whole second from 280 through 289.
- `range(290, 320)` — sampled every whole second from 290 through 319.

Instead of manually selecting every frame, the model extracted frames throughout these time ranges and ran SAM within the selected ROI.

### 3. Selecting the best frames from automated output

After SAM processed the sampled frames, the segmentation overlays were reviewed. Good frames were selected by entering their timestamps into `selected_times`.

This allowed the pipeline to automatically extract and segment frames throughout the ROI, while still allowing us to choose the best-quality images for the candidate pool.

## Data produced

| **Variable / object** | **What it contains** |
|---|---|
| `frame_seconds` | Manually chosen timestamps for the initial test frames |
| `roi` | Coordinates of the rectangular region containing the cow |
| `selected_times` | Timestamps selected for processing after reviewing frames and segmentation results |
| `cow_image_pool` | Dictionary containing the cropped and segmented cow images |
| `cow_id` | Identity label assigned to each image, such as Cow 1, Cow 2, or Cow 3 |
| Embedding list | Numeric vector for each cropped cow image, associated with its video path, timestamp, and cow ID |
| `embedding_pool` | Dictionary storing the embeddings from the cropped cow images for future comparisons |

## Why this pipeline matters

The milking-parlor videos provide images of cows as they pass through the parlor, potentially capturing different angles and coat patterns over time. By segmenting cows from the background and converting their images into embeddings, we can build a collection of visual fingerprints for individual cows.

These fingerprints can eventually be compared across videos to recognize cows without relying exclusively on ear tags. The milking-parlor and calving-pen pipelines can contribute to a shared candidate pool, allowing a cow identified in one setting to potentially be recognized in the other. 


```mermaid
flowchart TD
    subgraph P1["PART I: COW IMAGE EXTRACTION"]
        direction TB
        A1["<b>Original Milking Parlor Video</b><br/>EntryParlor17Nov.avi"]
        A2["<b>Frame Extraction & ROI Definition</b><br/>OpenCV · [240, 60, 300, 190]"]
        A3["<b>SAM Segmentation & Visual Inspection</b><br/>SAM-B · Segmentation masks"]
        A4["<b>Manual Timestamp Selection</b><br/>TimeSecond.xlsx → selected_times"]
        A5["<b>Selected Frame Segmentation & Cropping</b><br/>Background removal · Individual cow images"]
        A6["<b>Build Cow Image Pool</b><br/>cow_image_pool"]
        A7["<b>Export ZIP File</b><br/>Nov17M1CropCowTeamVaca.zip"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6 --> A7
    end

    subgraph P2["PART II: EMBEDDING GENERATION"]
        direction TB
        B1["<b>Import & Extract ZIP File</b><br/>/content/parlor_crops"]
        B2["<b>Image Preprocessing</b><br/>RGB → Resize → Tensor → Normalize"]
        B3["<b>DINOv3 Feature Extraction</b><br/>ViT-L/16 · Batch size = 8"]
        B4["<b>Generate Embedding Matrix</b><br/>113 images × 1,024 features"]
        B5["<b>Build Embedding Pool</b><br/>Embeddings + Image filenames + Model ID"]
        B6["<b>Save & Verify NPZ File</b><br/>parlor_embedding_pool.npz"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6
    end

    subgraph P3["PART III: DOWNSTREAM ANALYSIS"]
        direction TB
        C1["<b>Cow Order & BoviSync Matching</b><br/>Timestamp → CowOrder → Cow ID"]
        C2["<b>Compare Embedding Pools</b><br/>Milking parlor vs. Calving pen"]
        C3["<b>Similarity Calculation</b><br/>Cosine similarity"]
        C4["<b>Individual Cow Identification</b><br/>Potential matches & validation"]
        C1 --> C2 --> C3 --> C4
    end

    P1 --> P2 --> P3

    classDef part1 fill:#eaf2ff,stroke:#b9cdee,color:#1a1a1a
    classDef part2 fill:#eaf5ec,stroke:#bcd6c1,color:#1a1a1a
    classDef part3 fill:#efedfa,stroke:#cac6e6,color:#1a1a1a
    class A1,A2,A3,A4,A5,A6,A7 part1
    class B1,B2,B3,B4,B5,B6 part2
    class C1,C2,C3,C4 part3

    style P1 fill:#fafafa,stroke:#ddd
    style P2 fill:#fafafa,stroke:#ddd
    style P3 fill:#fafafa,stroke:#ddd
```
