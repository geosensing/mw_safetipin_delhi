# What predicts gender use on Delhi streets?

The unit is one Safetipin visit. The [restricted records](https://reproducibility.worldbank.org/catalog/565)
cover 26,560 audits in Delhi NCR from November 2013 through January 2016.
Ask for timestamps, point coordinates with their coordinate system, IDs,
and any original audit photos with permission for automated analysis.
Check both [coordinate pairs](https://microdata.worldbank.org/catalog/8299/data-dictionary/F10)
against the point file. Keep restricted files under ignored data/.

## Can archived street photos help?

[Inventory](inventory.csv) counts every image tagged New Delhi, India in
[Global Streetscapes](https://huggingface.co/datasets/NUS-UAL/global-streetscapes/tree/7bd2e7697a3cb5f74ff05bd718babdb927f8b60d/data/parquet),
including frames without people. This city tag covers a different area from
Delhi NCR. Of 1,371 frames, 157 fall within the audit months, all from two
days. A sequence is a series of camera frames. Counts are distinct within
each row. No audit locations have been matched. This archive is a sample
of provider imagery.

Use Python with PyArrow (tested with 23.0.1). Run
`python3 inventory.py /path/to/parquet` with simplemaps.parquet and
metadata_common_attributes.parquet from the linked revision. Without an
argument the script reads the default Hugging Face cache. Compare stdout
with inventory.csv. Run `make check` for offline tests and lint.

## Pilot before scaling

1. Compare all audits to those with imagery by neighborhood, time and crowd
   rating. Inspect candidate pairs within 25 meters on the same street,
   checking camera direction, parallel streets and date gaps. Repeat at
   10 and 50 meters. Count distinct streets and visits as well as images.
2. On permitted images, compare two independent human ratings with Muse
   Contributor using the [blind prompt](prompt.txt), adapted from the
   streetsense litter rubric. Sample across sequences. Report disagreements,
   false positives, missed features and unclear rates separately by feature.
   Use same-visit photos for litter and nighttime illumination. Treat later
   images as a separate study of present-day conditions.
3. Use crowd to separate empty streets from occupied ones. Predict the ordered
   gender-use rating on occupied streets, which can include children
   ([Table A3](https://documents1.worldbank.org/curated/en/723631626710146405/pdf/Safety-First-Perceived-Risk-of-Street-Harassment-and-Educational-Choices-of-Women.pdf#page=61)).
   Compare time alone, then individual audit features, then image features
   on the same visits in held-out neighborhoods. Compare mean absolute
   error in rating steps. Exclude the composite safety score because it
   includes the outcome. If matches cover too few neighborhoods for this
   comparison, keep the images for measurement checks only.
