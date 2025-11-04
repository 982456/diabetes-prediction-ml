"""
run_training.py
---------------
Master script to run full ML pipeline:
1. Clean & preprocess data
2. Train models
3. Evaluate models
"""

import subprocess

print("Starting full ML pipeline...\n")

steps = [
    "python src/data_preprocessing.py",
    "python src/model_train.py",
    "python src/model_evaluate.py"
]

for step in steps:
    print(f"\nRunning: {step}")
    subprocess.run(step, shell=True, check=True)

print("\nPipeline execution complete.")
