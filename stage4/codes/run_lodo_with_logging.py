"""
Run LODO with detailed logging to file
"""

import torch
import sys
import warnings
from pathlib import Path

# Add stage3 codes to path
sys.path.insert(0, '/media/desk16/baoyuan/project6-SelfSuper-ECG/stage3/codes')

from stage4_run_single_experiment import run_experiment

warnings.filterwarnings('ignore')

# Redirect logging to file
log_file = Path("/tmp/lodo_ptbxl_detailed.log")

with open(log_file, 'w', buffering=1) as f:  # Line buffering
    sys.stdout = f
    sys.stderr = f

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Starting LODO experiment with target=PTBXL, device={device}", flush=True)

    try:
        results = run_experiment(
            exp_type='lodo',
            center='PTBXL',
            model_type='transformer',
            device=device
        )

        print(f"\nExperiment completed successfully!", flush=True)
        print(f"Results: {results}", flush=True)

    except Exception as e:
        print(f"\nERROR: {e}", flush=True)
        import traceback
        traceback.print_exc()

print("Done - check /tmp/lodo_ptbxl_detailed.log")
