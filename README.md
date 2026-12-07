# ao-cone-biomarkers

**AI-based cone photoreceptor detection and quantitative mosaic biomarkers for adaptive optics (AO) retinal imaging: a proof of concept for retinitis pigmentosa (RP).**

![tests](https://github.com/abedallbz/ao-cone-biomarkers/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![pytorch](https://img.shields.io/badge/PyTorch-U--Net-orange) ![license](https://img.shields.io/badge/license-MIT-green)

![pipeline](results/figures/fig1_pipeline.png)

> **About the data.** Annotated AO images of RP patients are not publicly available, so every number in this repository comes from a **simulator with known ground truth** (`conekit/simulate.py`). The results show that the pipeline works end to end and how errors propagate from detection to biomarkers. They are **not** clinical performance figures. The natural next step is validation on real, manually annotated confocal AOSLO data (see [Next steps](#limitations-and-next-steps)).

## Why

In RP, photoreceptors degenerate progressively. Adaptive optics ophthalmoscopy can resolve individual cones in the living eye, but counting them by hand is slow and subjective. Diseased mosaics also break the assumptions of classical detectors, which expect a regular, bright, hexagonal pattern. Reliable *automated* cone metrics could become imaging biomarkers for monitoring disease and as endpoints in clinical trials.

This repository builds the full chain from image to biomarker, and treats measurement reliability as a first-class output.

| Step | What it does | Code |
|---|---|---|
| **1. Data with ground truth** | Simulates confocal AOSLO cone mosaics: density vs. eccentricity, rods, vessel shadows, blur, eye motion and photon noise. RP progression is modelled as patchy cone loss, mosaic disorder, dim (non-waveguiding) cones and early rod loss, and the same eye can be re-imaged across visits. | `conekit/simulate.py` |
| **2. AI cone detection** | A small U-Net (0.48 M parameters, PyTorch) regresses a cone-centre heatmap. Peaks are found with sub-pixel refinement, and the result is scored with Hungarian matching against a classical baseline in the style of Li & Roorda (2007). | `conekit/model.py`, `conekit/detect.py` |
| **3. Quantification** | Computes density, nearest-neighbour and inter-cell distance, packing regularity (Voronoi six-sided %, NNRI, VDRI), relative reflectivity (heterogeneity and the fraction of dim cones), and a detection-free spacing estimate from the Yellott ring. | `conekit/metrics.py`, `conekit/quality.py` |
| **4. Reliable regions** | A learned model predicts how reliable detection will be in every window and flags ungradable images, so the pipeline does not report bad numbers silently. | `conekit/quality.py` |
| **5. Longitudinal analysis** | A simulated 2-year study of RP patients vs. controls: test-retest repeatability (CoR, ICC), linear mixed-effects models, biomarker ranking and a structure–function demo. | `conekit/stats.py`, `scripts/03_cohort_study.py` |

## Results (simulated data)

### Detection is robust where classical methods fail

Results on 420 held-out images, stratified by disease severity. Thresholds for both methods were tuned on a separate validation set.

| Severity | 0.0 | 0.3 | 0.6 | 0.9 | **All** |
|---|---|---|---|---|---|
| U-Net F1 | 0.998 | 0.989 | 0.977 | 0.975 | **0.985** |
| Classical F1 | 0.959 | 0.917 | 0.816 | 0.632 | **0.842** |

![detection vs severity](results/figures/fig3_detection_vs_severity.png)
![examples](results/figures/fig2_detection_examples.png)

### Density from AI detections agrees with the truth

Pearson r = 0.997. The Bland–Altman bias is −0.4%, with 95% limits of agreement from −7.8% to +7.5%. For the classical baseline, the mean absolute density error is 33%.

![density agreement](results/figures/fig4_density_agreement.png)

### Knowing when not to trust the measurement

The quality model accepts 97% of 64×64 px windows, and those windows have a mean local F1 of 0.985. The windows it rejects have a mean local F1 of 0.85. The model is conservative: most windows are good in simulation, so its Spearman ρ is only 0.44. Real data, with more variable image quality, is where this module matters most.

![quality](results/figures/fig5_quality_model.png)

### Which metric is the best biomarker of progression?

The simulated cohort has 24 RP patients and 24 controls, 3 retinal locations (0.3, 0.6 and 0.9 mm), visits at 0, 1 and 2 years, and two repeat scans at baseline: **576 images** in total, each processed by the full pipeline. 6 images were automatically flagged as ungradable. In gradable images, the AI-measured density was within 0.9% of the truth on average.

| Metric | Annual change in RP | Test-retest ICC | Responsiveness* | Years to exceed CoR |
|---|---|---|---|---|
| Cone density | **−8.8 % / year** | 0.998 | **4.45** | **0.6** |
| Inter-cell distance | +0.25 µm / year | 0.997 | 2.77 | 1.0 |
| NND regularity index | −1.20 / year | 0.904 | 0.96 | 2.9 |
| Six-sided Voronoi cells | −2.0 %-points / year | 0.978 | 0.55 | 5.0 |
| Fraction of dim cones | +0.018 / year | 0.704 | 0.47 | 5.8 |
| Nearest-neighbour distance | ≈ 0 | 0.998 | 0.09 | 32 |

\* Annual change in RP divided by the within-subject test-retest SD. Higher values mean the metric detects change in an individual eye sooner. The test-retest coefficient of repeatability (CoR) for density is 5.9%.

![cohort](results/figures/fig6_cohort.png)

Some of these findings are by construction of the simulator. Others are the kind of question this pipeline is meant to answer on real data:

* **Nearest-neighbour distance is a poor biomarker under *patchy* loss.** Surviving cones inside intact islands keep their neighbours, so the NND barely changes while density falls. Inter-cell distance and density capture the loss.
* **Bound-cell Voronoi density is biased under patchy loss.** Cells bordering a gap are often not "bound" and get excluded, so this repository counts cones per area for density and uses Voronoi cells only for regularity metrics (`conekit/metrics.py`).
* **The region of interest must be fixed (registered) across visits.** In an earlier version of the cohort script, choosing the "best-looking" region separately at each visit gave a density CoR of about 24% instead of 6%, because the patchy mosaic differs from place to place. Quality is therefore used to *flag* images rather than to move the ROI.
* The structure–function panel uses **simulated** sensitivity values. It only shows that the analysis code is ready for registered microperimetry data.

## Quick start

```bash
pip install -r requirements.txt
python scripts/01_train_detector.py   # ~8 min on a 2-core CPU (weights are already included)
python scripts/02_evaluate.py         # detection, density agreement, quality model  (~2 min)
python scripts/03_cohort_study.py     # simulated longitudinal study                (~5 min)
pytest -q
```

Use it on your own image (a registered and averaged confocal AOSLO image, ~0.5 µm/pixel):

```python
import numpy as np
from conekit.model import load_model, predict_heatmap
from conekit.detect import find_peaks
from conekit.metrics import mosaic_metrics

model = load_model("weights/cone_unet.pt")
img = ...                                    # 2-D float array scaled to [0, 1]
cones, confidence = find_peaks(predict_heatmap(model, img), threshold=0.25)
print(mosaic_metrics(cones, img.shape, um_per_px=0.5, image=img, border_px=6))
```

> Real images differ from the simulator, so expect to fine-tune the detector on a few annotated real images before trusting its output.

## Repository layout

```
conekit/            library: simulate · model · detect · metrics · quality · stats · plotting
scripts/            01 train · 02 evaluate · 03 cohort study (reproduce every figure and number)
results/            figures/, *.json summaries, per-image CSVs
weights/            trained U-Net (cone_unet.pt) and quality model (quality_model.pkl)
tests/              unit tests (geometry, metrics, matching, simulator invariants, model shapes)
```

## Limitations and next steps

1. **Close the simulation-to-real gap.** Validate on publicly released, manually annotated confocal AOSLO data (e.g. the Duke datasets accompanying Cunefare et al., 2017 and Garrioch et al., 2012), then fine-tune and compare with inter-grader agreement.
2. **Multimodal AO.** Add split-detector images, where dim cones that are invisible in confocal images can still be seen. This matters especially in RP.
3. **Multimodal registration.** Register AO montages to OCT (ellipsoid zone) and to microperimetry, so that structure–function relationships use real, co-located measurements.
4. **Uncertainty.** Use the per-cone confidence and test-time augmentation to give error bars on every biomarker.
5. **Realistic progression models**, informed by longitudinal patient data, including cone remodelling and enlargement.

## References

* Curcio CA, Sloan KR, Kalina RE, Hendrickson AE. Human photoreceptor topography. *J Comp Neurol* 1990;292:497–523.
* Song H, Chui TYP, Zhong Z, Elsner AE, Burns SA. Variation of cone photoreceptor packing density with retinal eccentricity and age. *IOVS* 2011;52:7376–7384.
* Li KY, Roorda A. Automated identification of cone photoreceptors in adaptive optics retinal images. *JOSA A* 2007;24:1358–1363.
* Cunefare D, Fang L, Cooper RF, Dubra A, Carroll J, Farsiu S. Open source software for automatic detection of cone photoreceptors in adaptive optics ophthalmoscopy using convolutional neural networks. *Sci Rep* 2017;7:6620.
* Garrioch R, Langlo C, Dubis AM, Cooper RF, Dubra A, Carroll J. Repeatability of in vivo parafoveal cone density and spacing measurements. *Optom Vis Sci* 2012;89:632–643.
* Cooper RF, Wilk MA, Tarima S, Carroll J. Evaluating descriptive metrics of the human cone mosaic. *IOVS* 2016;57:2992–3001.
* Cooper RF, Aguirre GK, Morgan JIW. Fully automated estimation of spacing and density for retinal mosaics. *TVST* 2019;8(5):26.
* Yellott JI. Spectral analysis of spatial sampling by photoreceptors: topological disorder prevents aliasing. *Vision Res* 1982;22:1205–1210.
* Duncan JL, Zhang Y, Gandhi J, et al. High-resolution imaging with adaptive optics in patients with inherited retinal degeneration. *IOVS* 2007;48:3283–3291.
* Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. *MICCAI* 2015.

## Author

**Abdulrahman Bazbouz**, MSc Computer Science. This is an independent proof of concept, built in December 2026 out of interest in AI for retinal imaging. Feedback is very welcome.
