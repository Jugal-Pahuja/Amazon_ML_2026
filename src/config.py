"""Paths and shared constants for the entity-resolution pipeline."""
import os

# <repo>/src/config.py
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
STUDENT_DIR = os.path.dirname(SRC_DIR)             # repo root

DATASET_DIR = os.path.join(STUDENT_DIR, "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
TEST_DIR = os.path.join(DATASET_DIR, "test")
OUTPUT_DIR = os.path.join(STUDENT_DIR, "output")
WORK_DIR = os.path.join(STUDENT_DIR, "work")

TRAIN_SOURCE1 = os.path.join(TRAIN_DIR, "train_source1.tsv")
TRAIN_SOURCE2 = os.path.join(TRAIN_DIR, "train_source2.tsv")
TRAIN_SOURCE3 = os.path.join(TRAIN_DIR, "train_source3.tsv")
TRAIN_GT = os.path.join(TRAIN_DIR, "train_ground_truth.tsv")

TEST_SOURCE1 = os.path.join(TEST_DIR, "test_source1.tsv")
TEST_SOURCE2 = os.path.join(TEST_DIR, "test_source2.tsv")
TEST_SOURCE3 = os.path.join(TEST_DIR, "test_source3.tsv")

MATCHING_OUT = os.path.join(OUTPUT_DIR, "matching_results.tsv")
CANDIDATE_OUT = os.path.join(OUTPUT_DIR, "candidate_pairs.tsv")

N_JOBS = max(1, (os.cpu_count() or 4))

# Blocking / candidate-generation knobs
MAX_CANDIDATES_PER_S1 = 120    # top-N candidates kept per S1 after blocking
MAX_BUCKET = 400                 # skip inverted-index buckets larger than this (non-discriminative)
MIN_TOKEN_LEN = 3                # ignore very short tokens as blocking keys
CHAR_N = 4                       # character n-gram size for name typo keys

# Model / threshold
NEG_PER_POS = 3                  # hard-negative sampling ratio for training
DEFAULT_THRESHOLD = 0.5          # overridden by validation-tuned threshold
