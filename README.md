# Stereo Mosaicing

Turns a video from a moving camera into a set of panoramas, each showing the scene from a slightly different viewpoint. Played in sequence, they give a 3D effect.

![Panoramas from a boat video](images/boat.png)

## How it works

1. **Track motion.** Detect Shi-Tomasi corners and follow them to the next frame with pyramidal Lucas-Kanade optical flow.
2. **Estimate the shift.** Discard movements above 10% of the frame size, then take the median, which resists the remaining outliers.
3. **Align all frames.** Chain the pairwise shifts into one shared coordinate system.
4. **Build the panoramas.** Cut a vertical strip from each frame, with a width based on camera speed, and blend the strips with feathered edges. Moving the strip position gives a new viewpoint.

![Feature matches between two frames](images/optical_flow.png)

OpenCV provides the corner detection and optical flow. Outlier filtering, global alignment, strip sampling and blending are my own code.

## More results

![Panoramas from a garden video](images/garden.png)

## Usage

```bash
pip install -r requirements.txt
```

```python
from mosaicing import extract_frames_from_video, generate_panorama, create_stereo_video

extract_frames_from_video("input.mp4", "frames")   # replaces the "frames" folder if it exists
panoramas = generate_panorama("frames", n_out_frames=10)
create_stereo_video(panoramas, "stereo.mp4")
```

## Limitations

The motion model is translation only. Zooming breaks it, and scenes with large depth differences show some ghosting.

---
Built for the Image Processing course (67829) at the Hebrew University of Jerusalem.
