import os
import sys

# Run from the repo root: `cd ours && pytest tests`
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
