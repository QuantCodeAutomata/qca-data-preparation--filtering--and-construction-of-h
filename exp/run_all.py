"""
Master script: runs all experiments in sequence.
"""
import subprocess, sys

scripts = [
    'data/generate_synthetic.py',
    'exp/run_exp1.py',
    'exp/run_exp2.py', 
    'exp/run_exp3.py',
    'exp/run_exp4.py'
]

for script in scripts:
    print(f'\n=== Running {script} ===')
    result = subprocess.run([sys.executable, f'/workspace/project/{script}'], 
                           capture_output=False, text=True)
    if result.returncode != 0:
        print(f'ERROR in {script}: returncode={result.returncode}')
