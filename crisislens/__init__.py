"""CrisisLens package.

macOS note: PyTorch and FAISS each ship their own OpenMP runtime (libomp). Loading both in one
process can crash with a segmentation fault. The settings below (applied before either library is
imported) make them share one runtime and use one OpenMP thread, which is also fast enough for a
corpus of this size.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
