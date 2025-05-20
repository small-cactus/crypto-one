import pyarrow
import fastparquet
import pathlib
import sys

print("pyarrow", pyarrow.__version__)
print("fastparquet", fastparquet.__version__)
pathlib.Path("features").mkdir(exist_ok=True)
print("features directory exists or created successfully.") 