"""One place for names, paths and the thresholds the gate and the monitors enforce."""
MODEL_NAME = "community-score"
TRACKING_URI = "sqlite:///mlruns.db"
ARTIFACT_DIR = "mlartifacts"
APPROVAL_RATE = 0.60

# The before-and-after gate. A candidate must clear every "block" rule to replace the champion.
GATE = {
    "min_auc_gain_lower_bound": -0.005,   # the 95% lower bound of (candidate - champion) AUC may not be below this
    "max_ece": 0.03,                      # expected calibration error on the reference period
    "min_air": 0.80,                      # adverse impact ratio at the operating approval rate ...
    "max_air_drop": 0.02,                 # ... and it may not fall more than this against the champion
    "max_band_reversals": 0,              # a safer score band may not have a higher bad rate than the band below it
    "max_share_moving_2_bands": 0.10,     # warn: this many members would see their score move two bands or more
    "max_score_psi": 0.25,                # warn: the score distribution lenders see would change this much
}
SCORE_BANDS = [0, 60, 70, 80, 85, 90, 95, 100]

# Monitoring thresholds, per day or per week of production traffic.
MONITOR = {"psi_warn": 0.10, "psi_alert": 0.25, "null_rate_jump": 0.05, "uncategorised_jump": 0.03,
           "early_late_rate_ratio": 1.20, "calibration_ratio": 1.20}
