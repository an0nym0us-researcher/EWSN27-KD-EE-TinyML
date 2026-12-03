import os

from common.data import DATA_ROOT


def results_dir(split, *parts):
    """<KDEE_DATA>/results/<split tag>/<parts...>, e.g. results_dir('60/20/20', 'teacher') -> /data/results/60-20-20/teacher"""
    d = os.path.join(DATA_ROOT, "results", split.replace("/", "-"), *parts)
    os.makedirs(d, exist_ok=True)
    return d


def teacher_weights(split):
    return os.path.join(results_dir(split, "teacher"), "TechRecognition.h5")
