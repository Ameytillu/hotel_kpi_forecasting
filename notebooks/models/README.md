# Models Directory

## Large Model Files Not Included

The trained model `.joblib` files are too large for GitHub (50-100 MB each). 

### How to Get the Models:

**Option 1: Train your own models**
1. Open and run `notebooks/training.ipynb`
2. This will generate all required model files in this directory

**Option 2: Download pre-trained models** (if available)
- Contact the repo owner for access to pre-trained models
- Place the `.joblib` files in this `notebooks/models/` directory

### Required Model Files:

The dashboard needs these 6 files in `notebooks/models/`:
- `rf_occupancy.joblib` + `features_rf_occupancy.joblib`
- `rf_adr.joblib` + `features_rf_adr.joblib`
- `rf_revenue.joblib` + `features_rf_revenue.joblib`

Without these files, the dashboard will show an error message prompting you to train models.
