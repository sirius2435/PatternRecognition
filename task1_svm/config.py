from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "task1_svm" / "results"

N_CLASSES = 10
N_FOLDS = 5
RANDOM_SEED = 42
KERNELS = ("linear", "rbf")
PREPROCESSING = ("none", "standardize")
C_VALUES = (0.1, 1.0, 10.0, 100.0)
GAMMA_MULTIPLIERS = (0.1, 1.0, 10.0)
SVC_TOLERANCE = 1e-3
