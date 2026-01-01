# Driver Gaze–Object Fixation Analysis (Advanced)

## Advanced Implementation
I implements an advanced gaze–object interaction analysis pipeline by mapping
eye-tracking gaze data from an ETG camera to a front-facing Garmin camera.

Key advanced components include:

- Automatic gaze coordinate mapping using ORB-based homography estimation
- Fixation-only gaze filtering (saccades excluded)
- Object detection and tracking on the Garmin video using YOLOv8
- Real-time estimation and visualization of total fixation duration per object
- Support for multiple object categories (pedestrian, car, bus, traffic signal)

Fixation duration is estimated using a frame-based approach, where fixation samples are
counted when the mapped gaze falls within an object's bounding box or segmentation mask.
## Two Advanced Implementations

I implemented and evaluated two different advanced approaches:

### advanced.py (Bounding Box–based)
- Uses YOLOv8 object detection and tracking
- Fixation is assigned when the mapped gaze point falls inside an object's bounding box
- ETG and Garmin frames are aligned using gaze metadata to reduce frame-rate drift
- Lightweight and robust for real-time processing

### advanced2.py (Segmentation Mask–based)
- Uses YOLOv8 instance segmentation and tracking
- Fixation is assigned only when the mapped gaze falls inside an object's segmentation mask
- ETG and Garmin videos are processed sequentially
- Provides more spatially precise but stricter fixation assignment

Note that both implementations rely on object detection and tracking.
The key difference lies in how fixation is assigned to objects.
In `advanced.py`, fixation is assigned based on bounding box inclusion,
whereas in `advanced2.py`, fixation is assigned only when the gaze point
falls inside the object's segmentation mask.

## Performance Comparison

The two implementations were compared using the following metrics:

- **Mapping valid ratio**: fraction of fixation samples successfully mapped to a valid pixel
  location in the Garmin video
- **Assignment ratio**: fraction of valid-mapped fixation samples assigned to a detected object

| Implementation | Mapping valid ratio | Assignment ratio |
|---------------|----------------------|------------------|
| advanced.py (bbox-based) | 0.995 | 0.350 |
| advanced2.py (mask-based) | 0.954 | 0.103 |

### Interpretation

The bbox-based implementation (`advanced.py`) achieves:
- More stable gaze-to-frame mapping
- Approximately **3.4× higher fixation-to-object assignment ratio**

The segmentation-based approach (`advanced2.py`) is more strict spatially, but suffers from
lower assignment rates due to frame synchronization issues and mask-level precision.
