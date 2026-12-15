import os
from pathlib import Path

QW = Path(os.environ['FM_SRC'])

def require(condition, message):
    if not condition:
        raise ValueError(message)
