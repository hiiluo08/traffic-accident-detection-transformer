"""Shared constants for the ACCIDENT multitask pipeline."""

FRAME_SAMPLE_RATE = 5
IMG_SIZE = 224
YOLO_CONF_THRESH = 0.3
YOLO_BATCH_SIZE = 16
DINO_BATCH_SIZE = 32

FEATURE_DIM_RGB = 768
FEATURE_DIM_FLOW = 768
FEATURE_DIM_PHYSICAL = 2
FEATURE_DIM_TOTAL = FEATURE_DIM_RGB + FEATURE_DIM_FLOW + FEATURE_DIM_PHYSICAL

MAX_LEN = 500
NUM_CLASSES = 5
BATCH_SIZE = 32
BASE_LR = 1e-4
WEIGHT_DECAY = 1e-3
ETA_MIN = 1e-6
MAX_EPOCHS = 30
PATIENCE = 6
TTA_STEPS = 3
OPTIMAL_BINARY_THRESHOLD = 0.20
BINARY_THRESHOLDS = [OPTIMAL_BINARY_THRESHOLD]

CRASH_TYPE_TO_ID = {
    "head-on": 0,
    "rear-end": 1,
    "t-bone": 2,
    "sideswipe": 3,
}
DEFAULT_CRASH_TYPE_ID = 4
CLASS_NAMES = ["Head-on", "Rear-end", "T-bone", "Sideswipe", "Single"]
VEHICLE_CLASS_IDS = [2, 3, 5, 7]

HDF5_REQUIRED_GROUPS = [
    "features",
    "bboxes",
    "flow_mags",
    "physical_dynamics",
    "metadata",
]
FEATURE_LAYOUT = "rgb_dinov2_768 + flow_dinov2_768 + osd_1 + ard_1"
