# MMD² analysis

This folder contains the scripts of the MMD² analysis that determines the methods and intensities of strategy 1 in the thesis, together with the extracted feature vectors, the image list of every sample and the computed values.

## Scripts

| Script | Step |
|---|---|
| `02_extract_features_all_datasets.py` | Extracts the feature vectors of all samples. The feature maps before the detection head of YOLO26n are taken at three scales, summarized by global average pooling and concatenated. A second run of the same script extracts the features of the three allmixed variants. |
| `03_compute_mmd_all_features.py` | Standardizes the feature vectors, estimates the kernel parameter gamma by the median heuristic and computes the MMD² of every variant against `realworld_A`. |
| `04_analyze_mmd_reductions.py` | Computes the change of every variant relative to the non-augmented sample of the same source. |
| `05_create_allmixed_best_value_folders.py` | Assembles `arma_allmixed_best_values`, `blender_allmixed_best_values` and `mixed_allmixed_best_values` from the variant datasets already created. |
| `06_create_mixed_arma_blender_best_values.py` | Assembles `mixed_arma_blender_best_values` from 250 randomly drawn images of each of the two source-specific combinations. |
| `07_extract_features_allmixed_best.py` | Extracts the feature vectors of `mixed_arma_blender_best_values`. |
