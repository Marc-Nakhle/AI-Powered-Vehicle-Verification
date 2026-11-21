# AI-Powered Vehicle Verification and Automated Alert System

## Senior Project — CSC 492A

**Institution:** American University of Technology  
**Department:** Computer Science  
**Student:** Marc Nakhle  
**Supervisor:** Dr. Walid Karam

## Project Overview

This senior project aims to develop an AI-powered vehicle
verification and automated alert system for security checkpoints.

The proposed system combines automatic license plate recognition
(ALPR), vehicle attribute recognition, database verification,
and automated notifications.

The current prototype focuses on recognizing Lebanese license
plates from videos captured by a fixed camera monitoring a
single lane of approaching vehicles.

## Current Implementation

The ALPR prototype uses:

- YOLOv8 for license plate detection.
- PaddleOCR for license plate text recognition.
- Motion-prediction tracking to associate detections across frames.
- Frame sampling to reduce unnecessary detection operations.
- OCR result caching and repeated-reading reduction.
- Plate confirmation and duplicate-event suppression.

The current protected implementation is:

`recognize_motion_optimized_working.py`

An earlier optimized implementation is also included:

`recognize_ocr_optimized_working.py`

## Experimental Results

Initial testing was performed using two vehicle videos:
`actualvideo.mp4` and `newvid.mp4`.

Results obtained during development:

- 8 out of 8 expected license plates correctly recognized
  across the two evaluated videos.
- Approximately 87% reduction in processing time compared
  with the initial implementation on the primary test video.
- Track fragmentation reduced from 25 to 11 tracks on
  the primary test video, a 56% reduction.
- Mobile OCR calls reduced from 44 to 30 on the primary
  test video, approximately 32%.

These results describe the evaluated test videos and should
not be interpreted as general accuracy guarantees.

The prototype currently operates slower than real time
on the development computer.

## Project Status

### Completed

- Initial research and selection of pretrained ALPR components.
- Integration of YOLOv8 and PaddleOCR.
- Initial testing using Lebanese vehicle footage.
- Video processing and plate tracking.
- OCR optimization and duplicate-event handling.
- Preliminary performance evaluation.

### Planned

- Vehicle color recognition.
- Vehicle type recognition.
- ASP.NET Core backend development.
- MySQL database integration.
- Vehicle verification and watchlist matching.
- Automated alerts.
- Full system integration and testing.

## Development Environment

The prototype was developed and tested on Windows using
Python, Ultralytics YOLOv8, OpenCV, and PaddleOCR.

The current tests use CPU-based inference.

## Original Project Attribution

This project builds upon the open-source
AutoVision-Plate-Recognition repository developed by
Georgio Ghnatios:

https://github.com/Ghantoos7/AutoVision-Plate-Recognition

The original repository provides the initial ALPR code
and pretrained model assets.

The senior-project work extends that foundation through
video-processing improvements, OCR optimization,
motion-prediction tracking, evaluation, and future
vehicle-verification functionality.

The original MIT License and copyright notice are retained
in the LICENSE file.

The original README is preserved as ORIGINAL_README.md.

## License

This repository retains the original MIT License.
See LICENSE for details.
