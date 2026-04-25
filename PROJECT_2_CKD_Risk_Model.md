# Project 2: CKD Progression Risk Model

**ROI:** Directly targets Interwell Health's chronic kidney disease domain
**Timeline:** 2-3 weeks (concurrent with MLOps platform)
**Portfolio Impact:** Healthcare ML + tabular expertise + HIPAA awareness + Databricks experience

---

## Business Justification

**Interwell gaps this addresses:**
- ✅ **Healthcare domain** — chronic kidney disease is Interwell's core business
- ✅ **Tabular ML in production** — gradient boosting, calibration, class imbalance
- ✅ **Databricks experience** — train on Community Edition (free)
- ✅ **HIPAA/PHI governance** — deidentification, audit trails, access controls
- ✅ **Feature stores & model registry** — deploy via your Proxmox MLflow
- ✅ **Drift monitoring** — Evidently AI for data/concept drift

**Clinical relevance:** CKD affects 37 million Americans. Early detection and progression modeling directly impacts patient outcomes and healthcare costs — exactly what Interwell does.

---

## Problem Definition

**Objective:** Predict CKD progression risk (Stage 3 → Stage 4/5) using standard clinical markers
**Target variable:** Binary classification (progression vs. stable within 12 months)
**Input features:** Labs (eGFR, creatinine, proteinuria), demographics, comorbidities, medications
**Clinical impact:** Enable early intervention, care coordination, resource allocation

**Why this matters:**
- Stage 4/5 CKD requires dialysis/transplant (high cost, poor outcomes)
- Early intervention at Stage 3 can slow progression
- Risk stratification helps prioritize limited specialist resources

---

## Data Strategy

### Option A: MIMIC-IV (Preferred — Real EHR Data)
**Pros:** Real ICU data, longitudinal, research-validated
**Cons:** Requires PhysioNet credentialing (~1 week approval)
**Features:**
- Demographics (age, sex, race, ethnicity)
- Labs (creatinine, eGFR, BUN, proteinuria, albumin)
- Comorbidities (diabetes, hypertension, heart failure)
- Medications (ACE inhibitors, diuretics, NSAIDs)
- Outcomes (dialysis initiation, kidney transplant, mortality)

**Setup:**
```python
# PhysioNet credentialing process
# 1. Create account at physionet.org
# 2. Complete CITI training course
# 3. Submit credentialing application
# 4. Download MIMIC-IV after approval
```

### Option B: UCI CKD Dataset (Fallback — Quick Start)
**Pros:** Immediately available, clean, well-documented
**Cons:** Small (400 patients), limited features, cross-sectional
**Use case:** Rapid prototyping, proof of concept

```python
# UCI Chronic Kidney Disease Dataset
# 400 instances, 24 features + class
# Features: age, bp, sg, al, su, rbc, pc, pcc, ba, bgr, bu, sc, sod, pot, hemo, pcv, wc, rc, htn, dm, cad, appet, pe, ane
# Target: ckd, notckd
from ucimlrepo import fetch_ucirepo
chronic_kidney_disease = fetch_ucirepo(id=336)
```

---

## Technical Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        RAW[Raw EHR Data<br/>MIMIC-IV]
        CLEAN[Cleaned Dataset<br/>Deidentified]
        FEATURES[Feature Store<br/>MinIO/MLflow]
    end
    
    subgraph "Training Pipeline (Databricks)"
        EDA[Exploratory Analysis<br/>Feature Engineering]
        SPLIT[Train/Val/Test Split<br/>Temporal Stratification]
        MODEL[XGBoost/LightGBM<br/>Hyperparameter Tuning]
        CALIB[Isotonic Calibration<br/>Probability Adjustment]
        FAIR[Fairness Audit<br/>Aequitas/Fairlearn]
        INTERP[Model Interpretation<br/>SHAP Analysis]
    end
    
    subgraph "MLOps (Proxmox)"
        REGISTRY[MLflow Registry<br/>Model Versioning]
        DEPLOY[FastAPI Service<br/>Inference Endpoint]
        MONITOR[Evidently Monitoring<br/>Drift Detection]
        DEIDENT[Presidio<br/>PHI Redaction]
    end
    
    subgraph "Production"
        API[Inference API<br/>Risk Scoring]
        AUDIT[Audit Logs<br/>Compliance Trail]
        DASH[Clinical Dashboard<br/>Risk Stratification]
    end
    
    RAW --> CLEAN
    CLEAN --> FEATURES
    FEATURES --> EDA
    EDA --> MODEL
    MODEL --> CALIB
    CALIB --> FAIR
    FAIR --> INTERP
    INTERP --> REGISTRY
    REGISTRY --> DEPLOY
    DEPLOY --> MONITOR
    DEIDENT --> API
    API --> AUDIT
    MONITOR --> DASH
```

---

## Implementation Plan

### Phase 1: Data Acquisition & EDA (Week 1)
**Goal:** Clean dataset with engineered features, ready for modeling

**Data Pipeline:**
```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_ckd_cohort(mimic_path):
    """
    Create CKD progression cohort from MIMIC-IV
    
    Inclusion criteria:
    - Age >= 18 at admission
    - CKD Stage 3 diagnosis (eGFR 30-59)
    - Minimum 6 months follow-up
    - Required lab values available
    """
    # Load core tables
    patients = pd.read_csv(f"{mimic_path}/patients.csv")
    admissions = pd.read_csv(f"{mimic_path}/admissions.csv")
    labevents = pd.read_csv(f"{mimic_path}/labevents.csv")
    
    # Feature engineering
    features = engineer_features(patients, admissions, labevents)
    
    # Define progression outcome
    # Progression = eGFR decline >30% or Stage 4/5 CKD within 12 months
    targets = define_progression_outcome(features)
    
    return features, targets

def engineer_features(patients, admissions, labs):
    """
    Clinical feature engineering
    
    Time-based features:
    - eGFR slope (rate of decline)
    - Proteinuria persistence
    - Blood pressure variability
    
    Comorbidity encoding:
    - Charlson Comorbidity Index
    - CKD-specific complications
    
    Medication features:
    - ACE inhibitor/ARB usage
    - Diuretic burden
    - Nephrotoxic medication exposure
    """
    pass  # Implementation details
```

**EDA Deliverables:**
- [ ] Dataset characterization (N, features, missingness)
- [ ] Progression rate analysis by subgroups
- [ ] Feature correlation matrix + clinical interpretation
- [ ] Class imbalance assessment
- [ ] Temporal data availability analysis

### Phase 2: Model Development (Week 1-2)
**Goal:** Production-ready model with proper validation and calibration

**Training on Databricks Community:**
```python
import databricks.mlflow as mlflow
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, precision_recall_curve
import shap

# Databricks Community Edition setup
# 1. Create free account at community.cloud.databricks.com
# 2. Upload cleaned dataset
# 3. Create training notebook

def train_ckd_model(train_df, val_df, test_df):
    """
    CKD progression model training pipeline
    """
    # Handle class imbalance
    pos_weight = (train_df['target'] == 0).sum() / (train_df['target'] == 1).sum()
    
    # Base model with optimal hyperparameters
    base_model = HistGradientBoostingClassifier(
        max_iter=1000,
        learning_rate=0.1,
        max_depth=6,
        min_samples_leaf=20,
        class_weight={0: 1, 1: pos_weight},
        random_state=42
    )
    
    # Probability calibration for clinical use
    calibrated_model = CalibratedClassifierCV(
        base_model, 
        method='isotonic',  # Better for tree models
        cv=5
    )
    
    # Train and validate
    calibrated_model.fit(train_df.drop('target', axis=1), train_df['target'])
    
    # Model evaluation
    val_probs = calibrated_model.predict_proba(val_df.drop('target', axis=1))[:, 1]
    val_auc = roc_auc_score(val_df['target'], val_probs)
    
    # Log to MLflow
    with mlflow.start_run():
        mlflow.log_param("pos_weight", pos_weight)
        mlflow.log_metric("val_auc", val_auc)
        mlflow.sklearn.log_model(calibrated_model, "ckd_risk_model")
    
    return calibrated_model

# SHAP explainability
def generate_model_explanations(model, X_test):
    """Generate SHAP explanations for clinical interpretability"""
    explainer = shap.TreeExplainer(model.base_estimator)
    shap_values = explainer.shap_values(X_test)
    
    # Feature importance plot
    shap.summary_plot(shap_values, X_test)
    
    # Save explanation artifacts
    return shap_values
```

**Model Validation:**
- [ ] Temporal validation (train on early data, test on later)
- [ ] Cross-validation within temporal splits
- [ ] Calibration curves (reliability diagrams)
- [ ] Discrimination metrics (AUC, precision-recall)
- [ ] Clinical utility assessment (decision curve analysis)

### Phase 3: Fairness & Bias Audit (Week 2)
**Goal:** Ensure equitable performance across demographic groups

**Fairness Assessment:**
```python
from aequitas import Group, Bias
import fairlearn.metrics as flm

def audit_model_fairness(y_true, y_pred_proba, demographics):
    """
    Comprehensive bias audit for CKD risk model
    
    Protected attributes: race, ethnicity, sex, age_group, insurance_type
    Fairness metrics: equalized odds, demographic parity, calibration
    """
    # Aequitas audit
    bias_df = pd.DataFrame({
        'score': y_pred_proba,
        'label_value': y_true,
        'race': demographics['race'],
        'sex': demographics['sex'],
        'age_group': demographics['age_group']
    })
    
    g = Group()
    xtab, _ = g.get_crosstabs(bias_df)
    
    b = Bias()
    bdf = b.get_disparity_predefined_groups(
        xtab, 
        original_df=bias_df,
        ref_groups_dict={'race':'white', 'sex':'male'},
        alpha=0.05
    )
    
    # Fairlearn metrics
    equalized_odds = flm.equalized_odds_difference(
        y_true, 
        y_pred_proba > 0.5,  # Binary predictions
        sensitive_features=demographics['race']
    )
    
    return bdf, equalized_odds

# Bias mitigation strategies
def mitigate_bias(model, X_train, y_train, sensitive_features):
    """Apply post-processing bias mitigation if needed"""
    from fairlearn.postprocessing import ThresholdOptimizer
    
    # Optimize decision thresholds per group
    mitigator = ThresholdOptimizer(
        estimator=model,
        constraints='equalized_odds',
        objective='balanced_accuracy_score'
    )
    
    mitigator.fit(X_train, y_train, sensitive_features=sensitive_features)
    return mitigator
```

**Audit Deliverables:**
- [ ] Fairness metrics by race, sex, age group, insurance type
- [ ] Calibration analysis across subgroups
- [ ] Performance disparities assessment
- [ ] Bias mitigation recommendations
- [ ] Documentation for regulatory compliance

### Phase 4: Deployment & Monitoring (Week 3)
**Goal:** Production deployment with HIPAA-aware infrastructure

**Deployment Pipeline:**
```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine
import mlflow.pyfunc

class HIPAACompliantCKDModel:
    """HIPAA-aware CKD risk prediction service"""
    
    def __init__(self, model_uri):
        # Load model from MLflow
        self.model = mlflow.pyfunc.load_model(model_uri)
        
        # Initialize PII detection/redaction
        self.analyzer = AnalyzerEngine()
        self.anonymizer = AnonymizerEngine()
        
        # Audit logger
        self.audit_log = self._setup_audit_logging()
    
    def predict_risk(self, patient_data, user_id):
        """
        HIPAA-compliant risk prediction
        
        1. Validate input data
        2. Redact/mask PII for logging
        3. Generate risk prediction
        4. Log prediction for audit trail
        5. Return structured response
        """
        # PII detection
        pii_entities = self.analyzer.analyze(
            text=str(patient_data), 
            language='en'
        )
        
        # Redact for logging
        anonymized_data = self.anonymizer.anonymize(
            text=str(patient_data),
            analyzer_results=pii_entities
        )
        
        # Model inference
        risk_score = self.model.predict(patient_data)[0]
        
        # Audit logging
        self._log_prediction(
            user_id=user_id,
            input_data=anonymized_data.text,  # PII-free
            prediction=risk_score,
            timestamp=datetime.now()
        )
        
        return {
            'risk_score': float(risk_score),
            'risk_category': self._categorize_risk(risk_score),
            'confidence_interval': self._calculate_ci(patient_data),
            'key_factors': self._get_shap_explanation(patient_data)
        }
    
    def _categorize_risk(self, score):
        """Clinical risk stratification"""
        if score < 0.3:
            return "Low Risk"
        elif score < 0.7:
            return "Moderate Risk"
        else:
            return "High Risk"

# FastAPI deployment
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

app = FastAPI(title="CKD Progression Risk API")
model_service = HIPAACompliantCKDModel("models:/ckd_risk_model/Production")

@app.post("/predict")
async def predict_ckd_risk(
    patient_data: dict,
    credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer())
):
    """HIPAA-compliant CKD risk prediction endpoint"""
    try:
        # Authentication/authorization
        user_id = validate_token(credentials.credentials)
        
        # Risk prediction
        result = model_service.predict_risk(patient_data, user_id)
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

**Monitoring Setup:**
```python
import evidently
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

def setup_drift_monitoring():
    """
    Configure drift detection for CKD model
    
    Monitors:
    - Input data distribution drift
    - Target/prediction drift  
    - Model performance degradation
    - Population characteristics shift
    """
    # Reference dataset (training data)
    reference_data = load_reference_data()
    
    # Drift detection report
    drift_report = Report(metrics=[
        DataDriftPreset(stattest='ks'),  # Kolmogorov-Smirnov for continuous
        TargetDriftPreset()
    ])
    
    # Schedule daily drift checks
    schedule_drift_monitoring(drift_report, reference_data)

# Airflow DAG for monitoring
from airflow import DAG
from airflow.operators.python import PythonOperator

def monitor_ckd_model():
    """Daily model monitoring pipeline"""
    # Check prediction volume/pattern
    # Calculate performance metrics
    # Detect data drift
    # Alert if intervention needed
    pass

ckd_monitoring_dag = DAG(
    'ckd_model_monitoring',
    schedule='@daily',
    start_date=datetime(2024, 1, 1)
)
```

---

## Clinical Dashboard

**Risk Stratification Interface:**
```python
import streamlit as st
import plotly.express as px

def clinical_dashboard():
    """Clinical decision support dashboard"""
    
    st.title("CKD Progression Risk Assessment")
    
    # Patient input form
    with st.form("patient_assessment"):
        col1, col2 = st.columns(2)
        
        with col1:
            age = st.number_input("Age", 18, 100, 65)
            egfr = st.number_input("eGFR (ml/min/1.73m²)", 15, 60, 45)
            proteinuria = st.selectbox("Proteinuria", ["None", "Trace", "1+", "2+", "3+"])
            
        with col2:
            diabetes = st.checkbox("Diabetes")
            hypertension = st.checkbox("Hypertension")
            ace_inhibitor = st.checkbox("ACE Inhibitor/ARB")
        
        submitted = st.form_submit_button("Calculate Risk")
        
        if submitted:
            # Model prediction
            risk_data = {
                'age': age,
                'egfr': egfr,
                'proteinuria_encoded': encode_proteinuria(proteinuria),
                'diabetes': diabetes,
                'hypertension': hypertension,
                'ace_inhibitor': ace_inhibitor
            }
            
            result = model_service.predict_risk(risk_data, "dashboard_user")
            
            # Risk visualization
            risk_gauge = create_risk_gauge(result['risk_score'])
            st.plotly_chart(risk_gauge)
            
            # Clinical recommendations
            st.subheader("Clinical Recommendations")
            if result['risk_category'] == "High Risk":
                st.error("High risk of progression. Consider nephrology referral.")
            elif result['risk_category'] == "Moderate Risk":
                st.warning("Moderate risk. Optimize medical management.")
            else:
                st.success("Low risk. Continue routine monitoring.")
            
            # SHAP explanation
            st.subheader("Key Risk Factors")
            for factor, importance in result['key_factors']:
                st.write(f"• {factor}: {importance:.2f}")
```

---

## Success Metrics

**Technical Performance:**
- [ ] AUC ≥ 0.80 on held-out test set
- [ ] Well-calibrated probability outputs (Brier score <0.20)
- [ ] Equitable performance across demographic groups (max ΔF1 <0.05)
- [ ] <100ms inference latency at 95th percentile

**Clinical Validation:**
- [ ] Feature importance aligns with clinical knowledge
- [ ] Risk stratification matches expert clinical judgment
- [ ] Model explanations are interpretable to clinicians
- [ ] Bias audit passes healthcare AI fairness standards

**Production Readiness:**
- [ ] HIPAA compliance verified (PII handling, audit trails)
- [ ] Drift monitoring operational
- [ ] API uptime >99.5%
- [ ] Complete model documentation and clinical validation

**Portfolio Impact:**
- [ ] Demonstrates healthcare domain expertise
- [ ] Shows production ML capabilities
- [ ] Proves tabular data modeling skills
- [ ] Exhibits regulatory compliance awareness

---

## Resume Integration

**How to present this work:**
- "*Built end-to-end CKD progression risk model on MIMIC-IV EHR data with XGBoost/LightGBM, deployed via MLflow with HIPAA-compliant inference API and real-time drift monitoring*"
- Lead with the healthcare impact, follow with technical implementation
- Emphasize Databricks training, Proxmox deployment, fairness auditing
- Include specific metrics (AUC, calibration, equity measures)

This project directly demonstrates your ability to handle Interwell's core use case while showcasing all the technical skills they're seeking.
