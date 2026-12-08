# Farm Record Extraction - Based on BoviSync Record System 
This folder contains files used to clean and pre-process the farm records before integrating the records into the pipeline.

## Farm Record Management Software
The farm involved in this project uses BoviSync software, so a lot of the item names were stored in BoviSync format. When records are pulled from other management systems (such as DairyComp305 or PCDart), care should be taken to change the item/column names. 

Pulling records from the farm record management software requires a basic understanding of generating lists/reports using the software, so that the correct time frame and appropriate items are included in the output CSV files. This step is not automated and needs to be manually performed before using the code files in this folder.

## Objectives
Generating of the reports needs to answer to the specific research question. Files shown in here aim to: 

1. Confirm the cows in the calving pen were present in the Nov 17th first milking shift (Nov17ParlorCalvingPenIDMatch113026.ipynb).
2. Generate a unique order of cows for each side of the parlor based on parlor milking records (BoviSyncCleaning.ipynb)
3. Compile separate parlor cow timestamp spreadsheets into one (MatchParlorIDClip11242026.ipynb) for downstream processing (TeamVacaParlorEmbeddingRightSide11302026.ipynb)
      
## How to Use
1. Prepare the following files: cow fresh events list, parlor milking list (with cow ID, milking units attach time and parlor stall number), separate spreadsheets of parlor cow timestamps.
2. Import files into appropriate farm record pipeline.
3. Set working directory and output folder.
