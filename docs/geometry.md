# Geometry: sizes of flat objects from one photo

`src/edgeml/geometry` measures circles and rectangles lying on a printed sheet from a single photo of a calibrated camera, in millimetres, and a synthetic study with exact ground truth measures how accurate that is and what each step of the method is worth.

![A synthetic test frame and its measurement](images/geometry-example.png)

*Left: a synthetic frame from the recorded study (1024 x 768, 340 mm away, lens distortion, noise, JPEG). Right: the measuring band as the method rectifies it, with the fitted shapes. True sizes: card 85.60 x 53.98 mm, discs 25, 18.5 and 12 mm, rectangle 40 x 25 mm.*

## The sheet

An A4 page with a ChArUco board of 7 x 11 squares of 25 mm (markers 18 mm, `DICT_5X5_100`) whose five middle rows are not printed. Objects lie in that blank band, 175 x 125 mm; the 24 chessboard corners above and below it give the plane.

The band is the design's main decision. Planar pose estimation is weakest at tilting the plane when the camera looks straight down, which is how people photograph things to measure, and a tilt error grows with the distance from the corners that fixed it. A prototype with the board above the objects and the objects beyond it read sizes up to 0.4% off from a fraction of a degree of tilt at 512 px across. With corners on both sides the objects lie between known points, and the pose's share of the error drops below what the study can resolve (the error budget below).

`edgeml geometry sheet` writes the sheet as a PNG at 24 px/mm with its resolution in the file, so a printer at "actual size" reproduces it. Printers still scale: measure the board's width (nominal 175 mm) and pass it to `measure` as `--board-width-mm`.

## The method

1. **Corners.** OpenCV's ChArUco detector finds the corners, then each one is refined again with `cornerSubPix` in a window as wide as the white margin between the square's corner and its marker (14% of a square, measured in pixels from the corner's grid neighbours). OpenCV's own pass stops at 0.1 px of movement; a fixed window is too wide for a distant board and pulls corners onto the markers. In a development check on ten synthetic frames this cut the mean corner error from 0.083 to 0.052 px at 1024 px across and left it unchanged at 512.
2. **Pose.** Planar PnP (IPPE), refined by Levenberg-Marquardt, with the calibrated intrinsics and lens distortion.
3. **Finding objects.** The band is resampled into a metric orthophoto at 10 px/mm by projecting each of its plane points through the lens model (a NumPy implementation of OpenCV's camera model, equal to `cv2.projectPoints` within 1e-6 px in the tests and three times faster on two million points). Otsu's threshold and the outer contours find the objects; blobs touching the band's border are left out.
4. **Edges.** Each contour point is projected into the photo, and the intensity profile across the edge is sampled there, every 0.1 px for 5 px each way. The edge is where the profile crosses halfway between the object's level and the paper's; the point is traced back to the plane through the lens model. Measuring in the photo matters: the orthophoto is an upsampled copy, and a first version that placed edges at its gradient maximum, which sits on a plateau in bilinearly interpolated data, was noisier than no subpixel step at all.
5. **Fits.** Circles: the algebraic (Kasa) fit, then Gauss-Newton on the geometric distances. Rectangles: four total-least-squares lines with points within 5 mm of a side's ends left out, so rounded corners (a bank card's are 3.18 mm) do not shrink the sides; the sides are the distances between opposite lines, the centre the mean of their four intersections, and a second pass re-sorts the points in the frame of the first fit.
6. **Blur.** Blur moves the half-level contour of a curved edge inwards by sigma^2 / 2R; a straight edge stays put. A numerical check on Gaussian-blurred discs matches sigma^2 / 2R within 2% for R/sigma >= 4. Sigma is measured from the edges themselves: circles fitted to the profiles' quarter and three-quarter crossings lie 1.349 sigma apart for a Gaussian blur. Each circle's radius gets sigma^2 / 2R back, and the correction is reported with the size.
7. **Thickness.** An object's top face is nearer the camera than the board, so `--thickness` lifts the plane: a 0.76 mm card measured on the board's plane at 40 cm reads 0.2% large.

## The synthetic study

`edgeml geometry study` renders photos of the sheet with five objects of exact size: an ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm, corners rounded to 3.18 mm), discs of 25, 18.5 and 12 mm, and a 40 x 25 mm rectangle.

- **Camera.** 1024 x 768, focal length 880 px (61 degrees across), barrel distortion k1 = -0.25, k2 = 0.08 and a little decentring.
- **Rendering.** The sheet is drawn once at 20 px/mm; objects are drawn from their signed distance, so a texel on the true outline is exactly half covered. Each pixel averages 3 x 3 rays traced through the lens and the pose to the sheet; then Gaussian blur, sensor noise and JPEG at quality 92. A test holds rendered corners to their true projection within 0.12 px RMS.
- **Calibration.** 20 views with the board anywhere in the frame, 260 to 420 mm away, tilted up to 40 degrees. The test frames are not among them.
- **Test frames.** Distance 340 and 440 mm, tilt 0, 20 and 35 degrees, blur sigma 0.6 and 1.4 px, noise sigma 2 and 6 grey levels: 24 conditions, 3 frames each with random azimuth and roll, 72 frames and 504 sizes.
- **Methods.** Every frame is measured six ways: the full method; without the subpixel step (the orthophoto's pixel contour); without the lens model (distortion terms set to zero); without the blur correction; with the true camera instead of the calibrated one; and with the true camera and the true pose. The last three add one error source at a time.
- **Intervals.** Errors in one frame share its pose and calibration, so the 95% intervals resample whole frames (1,000 bootstrap replicates).

## Results

Run `20261209T060214Z-geometry-full`, 2 minutes 14 seconds on 2 CPU cores, from commit `32d754b` with uncommitted changes (the work that became v0.3.0). Absolute error over the 504 sizes:

| Method | Median (95% CI), mm | 95th percentile (95% CI), mm | Worst, mm | Mean signed, mm |
|---|---|---|---|---|
| **Full** | **0.004** (0.004-0.005) | **0.018** (0.015-0.020) | 0.051 | -0.001 |
| Without the subpixel step | 0.096 (0.095-0.097) | 0.137 (0.133-0.142) | 0.200 | -0.096 |
| Without the lens model | 0.299 (0.276-0.345) | 1.168 (1.086-1.182) | 1.351 | +0.445 |
| Without the blur correction | 0.010 (0.008-0.011) | 0.074 (0.064-0.081) | 0.136 | -0.017 |
| True camera, pose from the photo | 0.005 (0.004-0.005) | 0.017 (0.015-0.020) | 0.050 | -0.001 |
| True camera and true pose | 0.003 (0.003-0.004) | 0.013 (0.012-0.017) | 0.036 | +0.000 |

What it shows:

1. **Edges and fits are the error; calibration and pose add almost nothing.** With the real camera and pose the 95th percentile is 0.013 mm; finding the pose in the photo makes it 0.017, and using the calibrated camera 0.018. Calibration recovered the focal length to 0.05 px of 880 and k1 to 7e-5 (reprojection RMS 0.042 px).
2. **The lens model is the largest single step.** Ignoring distortion costs up to 1.35 mm on the card's long side, and 0.22 to 0.35 mm even on the discs.
3. **The subpixel step removes a 0.1 mm bias.** A pixel contour runs through the centres of the object's boundary pixels, half a 0.1 mm pixel inside the true edge on every side: every size reads 0.08 to 0.13 mm small without it.
4. **The blur correction makes circles unbiased.** Uncorrected, the discs read small, the smaller the more: -0.024 mm at 25 mm, -0.033 at 18.5 and -0.052 at 12 (mean signed error; the theory's sigma^2 / R on the diameter). Corrected, all three are within 0.001 mm on average, and their spread drops from 0.019-0.036 to 0.006-0.008 mm (SD). Rectangles need no correction: -0.003 to 0.000 mm either way.
5. **Conditions barely matter in this range.** The 95th percentile is 0.015 mm at 340 mm and 0.020 at 440; heavier blur and noise cost a few thousandths.

The full report, with every slice and the calibration table, is `report.md` in the run directory; `rows.jsonl` holds every measurement.

## What the study does not cover

The synthetic numbers are the method's own error floor under a known optical model. A real photo adds error sources the renderer does not have:

- **The sheet.** A printer's scale error (often a few tenths of a percent, more with "fit to page") passes straight into every size unless the board's width is measured, and paper that is not flat bends the plane the method assumes.
- **Optics.** The blur is Gaussian here; a real lens's blur is not, and varies across the frame, so the blur correction is first-order there. Chromatic aberration, demosaicing and rolling shutter are absent.
- **Objects.** Synthetic objects are flat, dark and sharp-edged. A real card has a rounded edge profile and some thickness, whose side wall shows at an oblique view and widens one side by thickness x tan(tilt): photograph thick objects from nearly overhead. Shadows and glare are absent too.
- **Lighting.** Uniform here. Strong gradients can move Otsu's threshold, though not the edge positions, which use each profile's own levels.

## Real photos

```bash
uv run edgeml geometry sheet --out sheet.png        # print at actual size (100%)
# measure the board's width with a ruler: nominal 175 mm
uv run edgeml geometry calibrate calib/*.jpg --out camera.json
uv run edgeml geometry measure photo.jpg --camera camera.json --board-width-mm 174.6 --annotate out/
```

- **Calibration photos.** 15 to 25 photos of the sheet, flat on a table, at the resolution you will measure at, with the board in every part of the frame (corners included), near and far, tilted up to about 40 degrees. Fix the focus if the camera allows; autofocus changes the focal length. The command prints the reprojection RMS: above 0.5 px, a photo is blurred or the sheet is not flat.
- **Measuring.** Lay the objects in the blank band at least 3 mm from the printed squares, and photograph with both checkered bands in view. Objects must be darker than the paper: the method finds dark blobs, and a white or very light object has no dark outline for it to find. Pass `--thickness` for objects thicker than a sheet of paper. Each measured object prints its size, its edge residual and, for circles, the blur correction applied; `--annotate` writes a picture like the one above.
