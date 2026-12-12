# What predicts gender use on Delhi streets?

In 299 selected New Delhi street photos, a vision model recorded a female
pedestrian in 44. Removing the male pedestrian count increased prediction
error on held-out streets by 17%. After excluding nine photos taken at
nearly the same spot, the increase was 8%. Sidewalk and streetlight
detections added little. [See the results](importance.csv).

This pilot measures what models detect in photos. The planned Safetipin
study will examine a different outcome, the gender-use rating at each visit.

## Reproduce the photo analysis

From this directory, run the following commands in a Python virtual
environment. The model fits use [299 photo records](pilot.csv) and need
no external data or API keys.

```sh
python3 -m pip install -r requirements.txt
make check
python3 predict.py
python3 interpret.py
```

Each split column identifies rows used to fit the model, test it or skip
because of geographic overlap. The separate archive checks below require
the original Global Streetscapes metadata.

## Planned audit study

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
   Use same-visit photos for litter and nighttime illumination. For sidewalks and lamp fixtures, extend coverage in stages as described below.
3. Use crowd to separate empty streets from occupied ones. Predict the ordered
   gender-use rating on occupied streets, which can include children
   ([Table A3](https://documents1.worldbank.org/curated/en/723631626710146405/pdf/Safety-First-Perceived-Risk-of-Street-Harassment-and-Educational-Choices-of-Women.pdf#page=61)).
   Compare time alone, then individual audit features, then image features
   on the same visits in held-out neighborhoods. Compare mean absolute
   error in rating steps. Exclude the composite safety score because it
   includes the outcome. If matches cover too few neighborhoods for this
   comparison, keep the images for measurement checks only.

## How much can later photos tell us?

Run `python3 revisits.py /path/to/parquet > revisits.csv` with PyProj and
the same archive, including osm.parquet and segmentation.parquet.
[Global Streetscapes](https://github.com/ualsg/global-streetscapes)
provides model-labeled pixel counts. Road, Sidewalk and Street-Light in
[the paired frames](revisits.csv) are percentages of the archive's labeled
pixel total. Zero means no detection. The camera may have missed the feature.

For each early frame, take the closest later frame within 25 meters
(WGS84 geodesic distance), on the same OpenStreetMap way with headings
within 30 degrees. These are proposed screening rules. A way is a mapped
road segment. The archive assigns it by proximity, which can fail at
intersections. Inspect the actual views before treating any pair as comparable.
A later frame may match multiple early frames.

Of 157 early frames, 10, 17 and 25 have later neighbors within 10, 25 and
50 meters respectively. Each radius leaves seven matches after screening.
All seven compare one September 2015 Mapillary sequence with December 2021
KartaView photos on two ways. No road pixels were detected in any of the
seven early frames. These pairs cannot establish that sidewalks changed or
remained stable. The original paired photographs still need visual review.

### Once the audits arrive

- First use photos from the audit months. Record the date gap to each visit
  even within that window. A 2015 image can be two years after a visit.
- Add later photos through 2018, then through 2021, then newer imagery if
  available. Retain the closest-in-time usable photo per visit among
  same-street candidates, breaking ties by distance. Keep the original
  match when extending coverage. Report added visits and neighborhoods.
- Separately replace early photos with later ones where both exist. Compare
  ratings and prediction errors on the same visits with fixed neighborhood
  splits. This separates changes in measurement from changes in who enters
  the sample. Report by time gap and provider. If there is no usable overlap,
  label the expanded analysis as conditional on stability.
- Record unobservable features as unknown. Compare results excluding frames
  with zero detected road. Later litter and lamps in operation can be tested
  as exploratory predictors, never as observations of historical conditions.
  Later imagery supports retrospective associations only.

## Pilot using photo labels

To rebuild pilot.csv from source, run
`python3 -c 'from predict import prepare_data; prepare_data()'`.
Only this step needs the local
[companion study](https://github.com/geosensing/mw_crowdphotos) output
`../mw_crowdphotos/outputs/coded_photo_place_metadata.csv` and the archive
tables above plus places365.parquet. The public analysis starts with
pilot.csv and writes [prediction.csv](prediction.csv). These are selected New Delhi photos
from 2015–21 with at least one person or rider detected by Mask2Former.
No Safetipin labels enter this exercise.

The outcome is whether Muse counted at least one woman or girl walking
or standing. Zero includes unclear sightings. P counts people including
riders from Mask2Former. M counts male pedestrians from Muse. Using a
separate detector for P avoids constructing the total from the outcome.
M and the outcome still share a classifier and visibility problems.

The fitted log odds are −4.926 + 1.123 ln(1 + P) + 1.236 ln(1 + M).
Convert log odds z to probability with 1 / (1 + exp(−z)).
Coefficients come from fitting all 299 photos with L2-regularized
logistic regression (C = 1). Only one scene was labeled market.
The extended model adds indicators for any sidewalk or streetlight pixels.

For prediction, hold out each 300 m square in UTM zone 43N. Remove training
photos within 100 m of any held-out photo or sharing a mapped road ID.
Missing road IDs receive only the geographic exclusion. Average squared
probability errors across photos (Brier score, lower is better). The base
prediction is the remaining training fraction in each split. Pooled AUC
compares rankings across splits, so differences in training fractions can
distort it, especially for the base model. Use Brier for comparisons.

The nine 2017 frames share almost identical coordinates and account for
90 of 138 female pedestrian sightings. The exclusion check drops all nine.
The road check separately requires a positive road pixel count.
These comparisons describe co-detection. More people create more chances
to see a woman even at a fixed female share.

### Which predictors help?

Run `python3 interpret.py` on the same inputs. [Importance](importance.csv)
reports the percentage change in held-out Brier error after dropping each
predictor and refitting on the same splits. This measures information added
beyond the other three predictors. Correlated features can substitute for
one another.

[Composition](composition.csv) groups frames by the separate detector's
count of people including riders. Presence averages over photos. Female
share pools only Muse-classified pedestrians. For a descriptive benchmark,
keep the number n of classified pedestrians in each frame and give each an
independent chance p of being female, using the sample's pooled share.
Average 1 − (1 − p)ⁿ over photos in each group. This uses observed counts
and is not a predictive validation. Group travel and classification errors
can violate independence. After excluding the nine clustered frames,
p = 48/329. Among frames with eight or more people the benchmark gives
29.2% presence and the observed rate is 23/75 (30.7%).
