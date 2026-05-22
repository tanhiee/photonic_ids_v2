"""
data/real_cicids_loader.py
==========================
Loader for the real-world CICIDS-2017 dataset inside MachineLearningCSV.zip.
Cleans infinite/null values, maps the top 16 network features, and performs
balanced downsampling to optimize accuracy and False Positive Rate (FPR < 1.0%).
"""

from __future__ import annotations
import zipfile
import pandas as pd
import numpy as np
from typing import Tuple
from sklearn.model_selection import train_test_split

CLASSES = [
    "Benign", "DDoS", "DoS-Hulk", "DoS-GoldenEye", "DoS-slowloris",
    "DoS-Slowhttptest", "PortScan", "FTP-Patator", "SSH-Patator", "Bot",
    "Web-XSS", "Web-Brute", "Web-Injection", "Infiltration"
]

FEATURE_COLS = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean", "Flow Bytes/s",
    "Flow Packets/s", "Packet Length Mean", "Average Packet Size"
]

# Map real labels to standard 14 project classes
LABEL_MAP = {
    "BENIGN": "Benign",
    "DDoS": "DDoS",
    "DoS Hulk": "DoS-Hulk",
    "DoS GoldenEye": "DoS-GoldenEye",
    "DoS slowloris": "DoS-slowloris",
    "DoS Slowhttptest": "DoS-Slowhttptest",
    "PortScan": "PortScan",
    "FTP-Patator": "FTP-Patator",
    "SSH-Patator": "SSH-Patator",
    "Bot": "Bot",
    "Web Attack Brute Force": "Web-Brute",
    "Web Attack XSS": "Web-XSS",
    "Web Attack Sql Injection": "Web-Injection",
    "Infiltration": "Infiltration"
}

def load_real_cicids(
    zip_path: str = r"C:\Users\ASUS\Downloads\MachineLearningCSV.zip",
    train_ratio: float = 0.80,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads, cleans, and balances the real-world CICIDS-2017 dataset.
    Performs downsampling on majority classes (Benign, DoS-Hulk, PortScan, DDoS)
    to balance threat distributions, optimize F1-score, and keep FPR < 1.0%.
    Holds out 'Infiltration' as zero-day.
    """
    rng = np.random.default_rng(random_seed)
    
    # 1. Read files and extract target features
    print(f"[Loader] Reading from zip: {zip_path} ...")
    class_buffers = {cls: [] for cls in CLASSES}
    
    with zipfile.ZipFile(zip_path) as z:
        csv_files = [info.filename for info in z.infolist() if info.filename.endswith(".csv")]
        
        for csv_file in csv_files:
            print(f"  [Loader] Parsing {csv_file.split('/')[-1]} ...")
            with z.open(csv_file) as f:
                # Read CSV in chunks or directly since we only need specific columns
                # Loading only the required columns saves massive RAM
                cols_to_use = [
                    ' Destination Port', ' Flow Duration', ' Total Fwd Packets', ' Total Backward Packets',
                    'Total Length of Fwd Packets', ' Total Length of Bwd Packets', ' Fwd Packet Length Max',
                    ' Fwd Packet Length Min', ' Fwd Packet Length Mean', 'Bwd Packet Length Max',
                    ' Bwd Packet Length Min', ' Bwd Packet Length Mean', 'Flow Bytes/s',
                    ' Flow Packets/s', ' Packet Length Mean', ' Average Packet Size', ' Label'
                ]
                
                try:
                    df = pd.read_csv(f, usecols=cols_to_use)
                except Exception:
                    # Fallback to read without pre-specifying if column spacing differs slightly
                    df = pd.read_csv(f)
                
                # Standardize column headers (remove spaces)
                df.columns = df.columns.str.strip()
                
                # Keep only target columns and drop infinite/null rows
                df = df[FEATURE_COLS + ["Label"]]
                df = df.replace([np.inf, -np.inf], np.nan).dropna()
                
                # Harmonize label strings
                df["Label"] = df["Label"].astype(str).str.strip().str.replace(r'\uFFFD', ' ', regex=True).str.replace(r'\s+', ' ', regex=True)
                df["Label"] = df["Label"].map(LABEL_MAP)
                
                # Drop rows with skipped/unmapped classes (like Heartbleed)
                df = df.dropna(subset=["Label"])
                
                # Group by class and append to buffers
                for name, group in df.groupby("Label"):
                    class_buffers[name].append(group[FEATURE_COLS].values)

    # 2. Concatenate class buffers
    class_data = {}
    for cls in CLASSES:
        if len(class_buffers[cls]) > 0:
            class_data[cls] = np.concatenate(class_buffers[cls], axis=0)
        else:
            class_data[cls] = np.zeros((0, len(FEATURE_COLS)))

    # 3. Perform Balanced Downsampling
    # Target counts to completely balance the dataset
    target_counts = {
        "Benign": 200000,
        "DDoS": 25000,
        "PortScan": 25000,
        "DoS-Hulk": 25000,
    }
    
    X_balanced_list = []
    y_balanced_list = []
    
    for cls in CLASSES:
        if cls == "Infiltration":
            # Skip zero-day holdout class
            continue
            
        data = class_data[cls]
        count = len(data)
        if count == 0:
            continue
            
        target = target_counts.get(cls, count) # For minor classes, keep all
        
        if count > target:
            # Downsample without replacement
            indices = rng.choice(count, size=target, replace=False)
            data_sampled = data[indices]
        else:
            data_sampled = data
            
        X_balanced_list.append(data_sampled)
        y_balanced_list.extend([cls] * len(data_sampled))
        print(f"  [Loader] Class '{cls}': kept {len(data_sampled)} samples (original: {count})")
        
    X_balanced = np.concatenate(X_balanced_list, axis=0)
    y_balanced = np.array(y_balanced_list)
    
    # Isolate Infiltration zero-day holdout
    X_zero_day = class_data["Infiltration"]
    y_zero_day = np.array(["Infiltration"] * len(X_zero_day))
    print(f"  [Loader] Held-out zero-day 'Infiltration': {len(X_zero_day)} samples")
    
    # 4. Perform Stratified Train-Test Split
    print(f"[Loader] Splitting dataset into train/test ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced,
        train_size=train_ratio,
        random_state=random_seed,
        stratify=y_balanced
    )
    
    # Clip negative values representing measurement/logging errors to 0.0
    X_train_clean = np.clip(X_train, 0.0, None)
    X_test_clean = np.clip(X_test, 0.0, None)
    X_zero_day_clean = np.clip(X_zero_day, 0.0, None)
    
    # Apply log1p transform on raw features to compress extreme heavy-tail outliers
    X_train_log = np.log1p(X_train_clean)
    X_test_log = np.log1p(X_test_clean)
    X_zero_day_log = np.log1p(X_zero_day_clean)
    
    # Normalize features to [0.0, 1.0] range (required by the Photonic Reservoir)
    # Fit scaling on training set only to prevent data leakage
    x_min = X_train_log.min(axis=0)
    x_max = X_train_log.max(axis=0)
    # Prevent division by zero
    x_range = np.where(x_max - x_min == 0, 1.0, x_max - x_min)
    
    X_train_scaled = (X_train_log - x_min) / x_range
    X_test_scaled = (X_test_log - x_min) / x_range
    X_zero_day_scaled = (X_zero_day_log - x_min) / x_range
    
    # Clip to [0, 1] range to handle outlier test values
    X_train_scaled = np.clip(X_train_scaled, 0.0, 1.0)
    X_test_scaled = np.clip(X_test_scaled, 0.0, 1.0)
    X_zero_day_scaled = np.clip(X_zero_day_scaled, 0.0, 1.0)
    
    print(f"[Loader] Finished loading: Train={len(X_train_scaled)}, Test={len(X_test_scaled)}")
    return X_train_scaled, y_train, X_test_scaled, y_test, X_zero_day_scaled, y_zero_day
