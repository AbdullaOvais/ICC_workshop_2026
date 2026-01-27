# Comprehensive Analysis Enhancement for FINAL_* Models

## Summary

All FINAL_* model files in the anomalyDetection folder have been enhanced with comprehensive per-pair and per-fault anomaly detection analysis.

## Changes Made

### 1. New Utility Module: `analysis_utils.py`

Created a centralized utility module providing three main analysis functions:

- **`generate_per_pair_confusion_matrices()`**: Generates separate confusion matrices for each CU-DU pair
- **`generate_per_fault_confusion_matrices()`**: Generates separate confusion matrices for each fault type
- **`generate_combined_fault_pair_analysis()`**: Provides combined analysis showing performance for each fault type within each pair
- **`run_comprehensive_analysis()`**: Master function that runs all analyses

### 2. Enhanced Model Files

Updated the following files to include comprehensive analysis:

#### Updated Files:
1. **FINAL_Expert_Context_AE.py**
2. **FINAL_Context_AE.py**
3. **FINAL_BGMM.py**
4. **FINAL_JVGAN.py**
5. **FINAL_TSAE.py**
6. **FINAL_EXPERT_AE_GMM.py**

### 3. Analysis Features

#### Per-Pair Analysis
- **Separate confusion matrix** for each CU-DU pair:
  - srscu0_srsdu0
  - srscu0_srsdu1
  - srscu1_srsdu2
- **Metrics per pair**: Recall, Precision, F1-Score, Specificity
- **Visual output**: Heatmap with all pair confusion matrices side-by-side
- **CSV output**: Detailed metrics for each pair

#### Per-Fault Analysis  
- **Separate confusion matrix** for each fault type:
  - 0: Normal (no stress)
  - 1: CPU Stress
  - 2: Memory Stress
  - 3: Network Packet Loss
- **Metrics per fault**: Recall, Precision, F1-Score, Specificity
- **Visual output**: Heatmap with all fault type confusion matrices
- **CSV output**: Detailed metrics for each fault type

#### Combined Pair × Fault Analysis
- **Detection rate** for each fault type within each specific pair
- **Heatmap visualization**: Shows which pairs detect which faults best
- **CSV output**: Complete matrix of detection rates

## Output Files Generated

For each model, the following additional files are now generated:

### Per-Pair Analysis
- `{ModelName}_PerPair_ConfusionMatrices.png` - Visual heatmaps
- `{ModelName}_PerPair_ConfusionMatrices.csv` - Numerical results

### Per-Fault Analysis  
- `{ModelName}_PerFault_ConfusionMatrices.png` - Visual heatmaps
- `{ModelName}_PerFault_ConfusionMatrices.csv` - Numerical results

### Combined Analysis
- `{ModelName}_Pair_Fault_Analysis.csv` - Detection rates
- `{ModelName}_Pair_Fault_Heatmap.png` - Visual heatmap

### Example Output Files:
```
Expert_Context_AE_PerPair_ConfusionMatrices.png
Expert_Context_AE_PerPair_ConfusionMatrices.csv
Expert_Context_AE_PerFault_ConfusionMatrices.png
Expert_Context_AE_PerFault_ConfusionMatrices.csv
Expert_Context_AE_Pair_Fault_Analysis.csv
Expert_Context_AE_Pair_Fault_Heatmap.png
```

## Fault Type Mapping

The analysis uses the following fault type encoding:
- **0**: Normal (no stress/fault)
- **1**: CPU Stress
- **2**: Memory Stress
- **3**: Network Packet Loss

## Usage

The analysis runs automatically when you execute any of the FINAL_* model scripts:

```bash
python FINAL_Expert_Context_AE.py
python FINAL_Context_AE.py
python FINAL_BGMM.py
python FINAL_JVGAN.py
python FINAL_TSAE.py
python FINAL_EXPERT_AE_GMM.py
python FINAL_Raw_GMM_AE_Gating.py
```

## Console Output

Each model now provides detailed console output including:

```
======================================================================
PER-PAIR CONFUSION MATRICES (ModelName)
======================================================================

>>> Pair: srscu0_srsdu0
    Total Samples: 1234
    Confusion Matrix:
                Predicted
               Normal  Anomaly
    Actual Normal    980      20
          Anomaly     15     219
    Metrics:
      - Recall (Sensitivity): 0.9359
      - Precision: 0.9163
      - F1 Score: 0.9260
      - Specificity: 0.9800

[Similar output for other pairs...]

======================================================================
PER-FAULT TYPE CONFUSION MATRICES (ModelName)
======================================================================

>>> Fault Type: CPU Stress
    Total Samples: 456
    Confusion Matrix:
                Predicted
               Normal  Anomaly
    Actual Normal     50       5
          Anomaly     12     389
    Metrics:
      - Recall (Sensitivity): 0.9701
      - Precision: 0.9873
      - F1 Score: 0.9786
      - Specificity: 0.9091

[Similar output for other fault types...]

======================================================================
COMBINED PAIR × FAULT TYPE ANALYSIS (ModelName)
======================================================================

>>> Pair: srscu0_srsdu0
    CPU: 145/150 detected (96.67%)
    Memory: 98/105 detected (93.33%)
    Network: 112/120 detected (93.33%)
```

## Technical Implementation

### Key Changes to Each Model:

1. **Import Statement Added**:
   ```python
   from analysis_utils import run_comprehensive_analysis
   ```

2. **Analysis Call Added** (after df_analysis creation):
   ```python
   analysis_results = run_comprehensive_analysis(df_analysis, model_name="ModelName")
   ```

3. **Required DataFrame Columns**:
   - `pair_id`: CU-DU pair identifier
   - `Actual`: Ground truth labels (0=normal, 1=anomaly)
   - `Predicted`: Model predictions (0=normal, 1=anomaly)
   - `label_cu_stress_type`: Fault type on CU side
   - `label_du_stress_type`: Fault type on DU side

### Special Handling for FINAL_EXPERT_AE_GMM.py:

This file didn't originally create `df_analysis`, so additional changes were made:
- Added metadata retrieval during data loading
- Added sequence pair tracking
- Created `df_analysis` DataFrame with proper alignment
- Added comprehensive analysis call

## Benefits

1. **Granular Performance Insights**: Understand which pairs perform better/worse
2. **Fault-Specific Detection Rates**: Know which fault types are easier/harder to detect
3. **Cross-Analysis**: See how different pairs handle different fault types
4. **Visual Reports**: Easy-to-interpret heatmaps for presentations
5. **Data Export**: CSV files for further analysis in external tools

## Notes

- All analysis is backward-compatible with existing code
- Original model outputs remain unchanged
- Analysis runs automatically after model evaluation
- All visualizations use consistent color schemes and formatting
- CSV outputs include all raw metrics for reproducibility
