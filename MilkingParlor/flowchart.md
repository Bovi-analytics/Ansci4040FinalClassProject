```mermaid
flowchart TD
    GOAL["<b>GOAL</b><br/>Identify individual cows in milking parlor video<br/>so the same cow can be recognized in other parlor<br/>videos and in calving pen videos"]

    subgraph TRIED["WHAT WE TRIED FIRST AND WHY IT FAILED"]
        direction TB
        T1["<b>Attempt 1: YOLO detection</b><br/>Cows labeled as people or missed entirely,<br/>even at confidence 0.15"]
        W1["<b>Why it failed</b><br/>Bad camera angle and cows<br/>partly blocked by railings"]
        T2["<b>Attempt 2: Red line crossing</b><br/>Detect and track each cow as it crosses a line"]
        W2["<b>Why it failed</b><br/>Needs YOLO to detect and track every cow.<br/>YOLO missed cows or merged two overlapping<br/>cows into one, so crossing times were unreliable"]
        T1 --> W1
        T2 --> W2
    end

    INSIGHT["<b>Key insight</b><br/>Camera can't move, and every cow passes through<br/>the same area, so use a fixed ROI box<br/>with SAM instead of YOLO"]

    GOAL --> TRIED
    W1 --> INSIGHT
    W2 --> INSIGHT

    subgraph P1["PART I: GET CLEAN COW IMAGES"]
        direction TB
        S1["<b>Step 1: Look at frames</b><br/>Preview frames to see where the cow is<br/><i>Why: decide the ROI and candidate timestamps</i>"]
        S2["<b>Step 2: Set the ROI box</b><br/>Fit the whole cow, little background<br/><i>Why: less noise gives better SAM masks</i>"]
        S3["<b>Step 3: Hand-test on a few frames</b><br/>4 frames near 334 to 343 s, SAM with the ROI<br/><i>Why: confirm the ROI and SAM work before scaling up</i>"]
        S4["<b>Step 4: Automate the sweep</b><br/>SAM on every whole second, 280 to 319 s<br/><i>Why: cover all cows without picking frames by hand</i>"]
        S5["<b>Step 5: Manual timestamp selection</b><br/>Review overlays, keep good seconds as selected_times<br/><i>Why: ROI-based SAM is not always accurate,<br/>so a human filters bad masks</i>"]
        S6["<b>Step 6: Cut out each cow</b><br/>Largest mask, black out background, tight crop<br/>Saved to cow_image_pool<br/><i>Why: DINO should see the cow, not the barn</i>"]
        S7["<b>Step 7: Export ZIP</b><br/>113 crops saved as crop_Ns.png<br/><i>Why: crops persist between notebook sessions</i>"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    end

    INSIGHT --> P1

    subgraph P2["PART II: LABEL AND FINGERPRINT EACH COW"]
        direction TB
        L1["<b>Step 8: Load ZIP and assign IDs</b><br/>Sort by timestamp, label Cow 1, Cow 2, ...<br/><i>Why: every crop gets an identity,<br/>assuming one cow per crop in order</i>"]
        L2["<b>Step 9: Match to BoviSync</b><br/>Cow order in video = MilkOrder in records<br/>Gives ear tag EART and PaStall<br/><i>Why: real ground-truth IDs to check DINO against</i>"]
        L3["<b>Check:</b> in the first 20 stalls,<br/>7 ID readers failed, so those are NA"]
        L4["<b>Step 10: DINO embeddings</b><br/>113 crops become 113 numeric vectors<br/><i>Why: a numeric fingerprint can be compared by math</i>"]
        L5["<b>Embedding pool</b><br/>Saved as parlor_embedding_pool.npz"]
        L1 --> L2 --> L3 --> L4 --> L5
    end

    S7 --> L1

    subgraph P3["PART III: USE THE FINGERPRINTS"]
        direction TB
        D1["<b>Compare pools</b><br/>Milking parlor vs. other parlor videos<br/>and calving pen videos"]
        D2["<b>Cosine similarity</b><br/>Higher score means more likely the same cow"]
        D3["<b>Candidate matches and validation</b><br/>Check against known ear tags"]
        D1 --> D2 --> D3
    end

    L5 --> D1

    FINAL["<b>FINAL PIPELINE</b><br/>ROI then SAM then manual time selection then DINO"]
    D3 --> FINAL

    classDef fail fill:#fdecec,stroke:#e3a5a5,color:#1a1a1a
    classDef idea fill:#fff7e0,stroke:#e6cf85,color:#1a1a1a
    classDef part1 fill:#eaf2ff,stroke:#b9cdee,color:#1a1a1a
    classDef part2 fill:#eaf5ec,stroke:#bcd6c1,color:#1a1a1a
    classDef part3 fill:#efedfa,stroke:#cac6e6,color:#1a1a1a
    classDef goal fill:#f0f0f0,stroke:#999,color:#1a1a1a

    class T1,W1,T2,W2 fail
    class INSIGHT idea
    class S1,S2,S3,S4,S5,S6,S7 part1
    class L1,L2,L3,L4,L5 part2
    class D1,D2,D3 part3
    class GOAL,FINAL goal

    style TRIED fill:#fafafa,stroke:#ddd
    style P1 fill:#fafafa,stroke:#ddd
    style P2 fill:#fafafa,stroke:#ddd
    style P3 fill:#fafafa,stroke:#ddd
```
