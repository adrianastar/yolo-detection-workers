"""Train an Ultralytics YOLO model on the prepared worker PPE dataset."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from pipeline.scripts.step5_run_yolo import main


if __name__ == "__main__":
    main()
