# Dataset protocol and access

|Role|Labels|Entries|Use|
|---|---:|---:|---|
|Train-ID|36|90,770|Stage-A and stage-B ID supervision|
|Calibration-ID|36|5,698|Teacher selection; development split2784 threshold /2914 ID evaluation|
|Threshold-ID|36|5,609|Formal fixed workpoints only|
|Test-ID|36|11,492|Known acceptance and naming|
|Train-Aux|10|21,489|Auxiliary rejection training|
|Test-OOD|15|32,579|Unknown catalog labels not used in current training|

Total167,637 entries. Labels include mineral varieties and group-level labels; catalog-label disjointness is not a proof of mineral-species disjointness. Ruby/sapphire and generic zeolite labels require this distinction.

The project owner confirmed that all three image pools were downloaded from Mindat and cleaned. This package redistributes **no photographs**. Original per-image URLs, photographer permissions and physical specimen IDs are not completely reconstructed; do not describe this as a fully redistributable or specimen-independent benchmark. The exact manifest and byte hashes enable identity checking once authorized local copies are obtained, not downloading or licensing them.

`data/manifests/v23.csv.gz` is a lossless gzip copy of the locked CSV. `image_sha256.csv.gz` contains a reduced byte-hash inventory. File hashes and the original uncompressed manifest SHA are in `release/source_provenance.json`. Paths are relative to a user-supplied dataset root, never a historical server path.

ID pictures use the locked Train/Calibration/Threshold/Test roles; approximate split targets were80:5:5:10, with filename-derived grouping and exact-copy handling. File groups are not confirmed physical specimens. Train-ID frequency imbalance is about84-fold;15-label unknown images are dominated by Calcite, so macro FAR is the primary rejection measure.

Development folds keep all36 ID labels and hold out two of the10 auxiliary labels: Barite/Molybdenite; Dolomite/Vesuvianite; Apatite/Zircon; Muscovite/Titanite; Rutile/Spinel. Each trains with the other8. All10 are used for final stage-B training. The folds share ID images and overlapping auxiliary pools; they are not ten independent training replicates when paired with two Teachers.

Frozen quality sensitivity removes predefined candidates, not score-selected examples. Threshold/Test-ID/Test-OOD counts become5560/11360/32424. There were18 same-role/same-label byte-duplicate pairs,1369 pHash candidate pairs, and one truncated formal-OOD image handled by the historical evaluation. These are disclosed in `data/audit/`. pHash candidates are not automatically confirmed duplicates; no claim of complete label/specimen/permission validation follows from the audit.
