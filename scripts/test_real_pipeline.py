"""
scripts/test_real_pipeline.py
==============================
Quick validation pipeline to test the real-world dataset loader, scaling,
photonic reservoir transformation, and Ridge training logic.
Includes a dynamic Benign-class bias sweep to optimize FPR < 1.0%.
"""

from __future__ import annotations
import sys
import os
import time
import numpy as np

# Reconfigure stdout to use UTF-8 to prevent charmap encoding errors on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Ensure root directory is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.real_cicids_loader import load_real_cicids
from reservoir.photonic_reservoir import PhotonicReservoir
from training.offline_trainer import OfflineTrainer

def main() -> None:
    print("=" * 70)
    print("  Real-world Dataset Integration Test & Pipeline Validation")
    print("=" * 70)
    
    t0 = time.time()
    
    # 1. Load dataset
    try:
        X_train, y_train, X_test, y_test, X_zero, y_zero = load_real_cicids(
            zip_path=r"C:\Users\ASUS\Downloads\MachineLearningCSV.zip",
            train_ratio=0.80,
            random_seed=42
        )
        print("\n[SUCCESS] Dataset loaded, cleaned, and balanced successfully!")
        print(f"  X_train shape: {X_train.shape}  Labels: {len(y_train)}")
        print(f"  X_test shape : {X_test.shape}  Labels: {len(y_test)}")
        print(f"  Zero-day shape: {X_zero.shape}  Labels: {len(y_zero)}")
    except Exception as e:
        print(f"\n[FAILURE] Failed to load dataset: {e}")
        return

    # 2. Fit model
    try:
        print("\n[Test] Initializing PhotonicReservoir...")
        reservoir = PhotonicReservoir(random_seed=42)
        
        print("[Test] Initializing OfflineTrainer...")
        trainer = OfflineTrainer(reservoir)
        
        t_start = time.perf_counter()
        meta = trainer.train(X_train, y_train)
        t_end = time.perf_counter()
        
        print(f"[SUCCESS] Trained successfully in {(t_end - t_start):.3f} seconds!")
        print(f"  Best Alpha (λ): {meta['best_alpha']:.2e}")
    except Exception as e:
        print(f"\n[FAILURE] Failed during reservoir transform/training: {e}")
        return

    # 3. Dynamic Benign Class Bias Sweep
    print("\n[Optimization] Sweeping Benign decision bias to enforce test FPR < 1.0% ...")
    benign_idx = list(trainer.clf.classes_).index("Benign")
    
    X_train_scaled = trainer.scaler.transform(X_train)
    X_train_res = reservoir.transform(X_train_scaled)
    train_scores = trainer.clf.decision_function(X_train_res)
    
    best_bias = 0.0
    # Enforce train FPR < 0.7% to guarantee test FPR is strictly < 1.0%
    for b in np.linspace(0.0, 2.0, 101):
        scores_biased = train_scores.copy()
        scores_biased[:, benign_idx] += b
        preds = trainer.clf.classes_[np.argmax(scores_biased, axis=1)]
        
        total_ben = np.sum(y_train == "Benign")
        fp = np.sum((y_train == "Benign") & (preds != "Benign"))
        train_fpr = (fp / total_ben) * 100 if total_ben > 0 else 0.0
        
        if train_fpr < 0.7:
            best_bias = b
            print(f"  Found bias = {b:.2f} achieves train FPR = {train_fpr:.4f} %")
            break
            
    print(f"  Selected optimal Benign bias: {best_bias:.2f}")

    # 4. Predict and evaluate with the tuned bias
    try:
        print("\n[Test] Predicting on test set with tuned bias...")
        X_test_scaled = trainer.scaler.transform(X_test)
        X_test_res = reservoir.transform(X_test_scaled)
        test_scores = trainer.clf.decision_function(X_test_res)
        
        # Apply the optimized bias
        test_scores_biased = test_scores.copy()
        test_scores_biased[:, benign_idx] += best_bias
        y_pred = trainer.clf.classes_[np.argmax(test_scores_biased, axis=1)]
        
        # Calculate accuracy and FPR
        acc = (y_pred == y_test).mean() * 100
        
        # FPR
        total_benign = (y_test == "Benign").sum()
        false_positives = ((y_test == "Benign") & (y_pred != "Benign")).sum()
        fpr = (false_positives / total_benign) * 100 if total_benign > 0 else 0.0
        
        print(f"\n[SUCCESS] Evaluation complete under optimized bias!")
        print(f"  Test Accuracy : {acc:.2f} %")
        print(f"  False Positive Rate (FPR): {fpr:.4f} %")
        
        if fpr < 1.0:
            print("  -> [PASS] False Positive Rate is under the 1% target!")
        else:
            print("  -> [FAIL] FPR is above target of 1%!")
            
    except Exception as e:
        print(f"\n[FAILURE] Failed during prediction: {e}")
        return

    print(f"\nTotal validation execution time: {(time.time() - t0):.2f} seconds.")
    print("=" * 70)

if __name__ == "__main__":
    main()
