# YOLO models for the "Track all" tab

Put your Ultralytics YOLO `.pt` file here (for example the `best.pt` from
`runs/detect/train/weights/` after training), then restart the server.

- The first `.pt` in this folder (alphabetical order) is loaded. To choose one explicitly,
  set `TRACKER_YOLO_MODEL=models/your_model.pt` (environment variable or `backend/.env`).
- Detection, segmentation and pose models work (their boxes are tracked). Classification
  and OBB models do not.
- The class names come from the model itself. People and vehicle classes are ticked by
  default; change the default with `TRACKER_YOLO_CLASSES=person,car,truck`.
