# Crop Yield Prediction & Risk Classification using Artificial Neural Networks

## 1. Project Overview
This project builds an end-to-end, leak-free machine learning and deep learning pipeline to predict continuous crop yield (`Yield_t_ha`), detect low-yield risk (binary classification), and classify farm productivity (`Low`, `Medium`, `High`) using agronomic, soil, and climate records (2020-2025).

## 2. Key Findings
- **Data Cleaning & Integrity:** Removed 100 duplicate `Record_ID` entries, standardized inconsistent text casing/whitespace (`Region`, `Crop_Type`, `Soil_Type`, `Irrigation_Type`), flagged physically impossible sensor values (`Rainfall_mm < 0`, `Soil_pH > 14`, `Avg_Temperature_C > 60`, `Humidity_pct > 100`, `Soil_Moisture_pct < 0`, `Fertiliser_kg_ha > 500`), and removed synthetic noise (`Random_Sensor_Value`).
- **Leak-Free Temporal Split:** Trained on 2020-2023, validated on 2024, and evaluated once on 2025. Excluded `Record_ID` and `Farm_ID` from predictors so models generalize across farms rather than memorizing IDs.
- **Primary Yield Drivers:** `Previous_Yield_t_ha` (+0.61) and `Nitrogen_kg_ha` (+0.20) showed the strongest positive associations with yield, while `Heat_Stress_Days` (-0.22) and `Avg_Temperature_C` (-0.19) were the strongest negative drivers.
- **Controlled Experimentation:** `32-16` architecture with `ReLU`, `He` initialization, `Adam (lr=0.001)`, feature scaling, `L2` regularization, and `EarlyStopping` outperformed unscaled inputs, `Zeros` initialization (symmetry/dying ReLU), and `Sigmoid` activations (vanishing gradients).
- **Scenario Analysis:** Simulated drought, extreme heat, and pest outbreak scenarios consistently reduced predicted yield and increased low-yield risk probabilities across all three models.

## 3. Repository Contents
- `Crop_Yield_ANN.ipynb` - Complete executed notebook covering EDA, NumPy neural networks, Keras models, controlled experiments, scenario tests, and debugging.
- `experiment_tracker.csv` - Logged validation RMSE, runtime, and epochs across all controlled experiments.
- `crop_preprocessor.joblib` - Fitted leak-free `ColumnTransformer` (median/mode imputers, `StandardScaler`, `OneHotEncoder`).
- `yield_regression_model.keras` - Trained Keras regression model (`Yield_t_ha`).
- `low_yield_risk_model.keras` - Trained class-weighted Keras binary classifier.
- `productivity_class_model.keras` - Trained Keras 3-class productivity classifier.

## 4. Execution Instructions
1. Install dependencies: `pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib`
2. Open and run `Crop_Yield_ANN.ipynb` sequentially from top to bottom (ensure the raw dataset path in Cell 1 matches your local directory).
3. To run inference on new farm records without retraining, load `crop_preprocessor.joblib` and the `.keras` model files as shown in Section 7 of the notebook.
