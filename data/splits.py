"""Deterministic train/dev split for Spreadsheet-RL ExcelForum tasks (dev = ~2.5%, used only for checkpoint selection)."""
import hashlib


def is_dev(task_id, mod=40):
    return int(hashlib.md5(task_id.encode()).hexdigest(), 16) % mod == 0
