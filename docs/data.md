# Data pipeline

### PAD-UFES-20 subset

The [official PAD-UFES-20 release](https://data.mendeley.com/datasets/zr7vgbcyr2/1) contains smartphone clinical photographs and associated metadata. These are clinical photographs, not dermoscopy images. DermaSense retains only the following three labels:

| Label | Class | Images |
|---|---|---:|
| SCC | Squamous cell carcinoma | 192 |
| SEK | Seborrheic keratosis | 235 |
| NEV | Nevus | 244 |
| **Total** | **482 patients** | **671** |

The publisher groups Bowen's disease with SCC and reports biopsy confirmation for SCC; benign categories may be diagnosed by dermatologist consensus. The source data is licensed under **CC BY 4.0**. See [NOTICE.md](../NOTICE.md) for attribution.

`download_subset.py` reads ZIP directory information and selected compressed entries using HTTP byte ranges. It retrieves the required images without downloading every image archive in full. It checks metadata against the publisher's SHA-256, checks each selected ZIP entry's CRC32, verifies image decoding and writes a local SHA-256 manifest. Expected class counts are asserted. The retained original-resolution PNGs occupy approximately 833 MB. Downloaded images, clinical records and weights are excluded from Git.

The fallback `prepare_data.py` downloads full archives and then extracts the subset. Neither downloader automatically deletes staging files. The selective downloader may retain the publisher metadata CSV in `downloads/`; the filtered records used by training are in `data/metadata.csv`.

### Clinical feature processing

The clinical router uses six fields:

| Field | Processing |
|---|---|
| `age` | Training-set median imputation, standardization and missing-value indicator |
| `region` | One-hot anatomical location |
| `itch`, `hurt`, `bleed`, `elevation` | One-hot categorical symptom indicators |

Categorical vocabularies include explicit missing and unknown categories. Preprocessing is fitted on the training partition and saved with the checkpoint. During the final development refits, it is fitted on the combined training and validation partition. The saved encoder determines the input dimension; it is not hardcoded in the classifier.

All original metadata columns remain available locally, but diagnosis, IDs and biopsy status are never model inputs. Gender, lesion diameters, skin type and cancer-history fields were excluded because their missingness was strongly associated with class in this subset: approximately 80% of SEK and 69.3% of NEV versus 0% of SCC for several such fields. Growth/change fields also had unequal missingness. This reduces a known collection shortcut; it does not establish that all dataset bias has been removed.

### Patient-disjoint partitions

`train.py` constructs seven stratified group folds using seed 42. Five folds form training, one validation and one test. Groups join records sharing a patient, an exact image hash or a bare lesion ID. There are 669 unique image hashes and 15 bare lesion IDs shared across different patient IDs; the latter are grouped conservatively rather than assumed to be unrelated ID collisions.

| Partition | Images | Patients | SCC | SEK | NEV |
|---|---:|---:|---:|---:|---:|
| Training | 479 | 346 | 137 | 168 | 174 |
| Validation | 96 | 68 | 28 | 33 | 35 |
| Test | 96 | 68 | 27 | 34 | 35 |
| Final development refit: train + validation | 575 | 414 | 165 | 201 | 209 |

Assertions check that patient IDs, bare lesion IDs and exact image hashes do not cross the relevant partitions. The grouping is approximate stratification; whole groups are preserved rather than forcing exact percentages. Split construction does not optimize any model score. Counts are recorded in [split_summary.json](../results/run_01/split_summary.json).
