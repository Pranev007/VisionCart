# Implementation Details

## Overview

VisionCart is a webcam-based checkout application. It detects objects in live
video, tracks them, adds billable items to a cart and saves a CSV receipt.

## Technology

| Tool | Use |
|---|---|
| Python | Programming language |
| YOLOv8n (Ultralytics) | Object detection, pretrained on COCO |
| ByteTrack | Keeps an ID for each object across frames |
| OpenCV | Webcam capture and image encoding |
| Streamlit | Web interface |
| CSV files | Receipt storage (no database) |

## Workflow

    Webcam -> Latest frame -> YOLOv8n detection -> ByteTrack tracking
           -> 3-frame confirmation -> Cart -> Bill -> CSV receipt

## Modules

The source code is in the `src/` folder.

| File | Responsibility |
|---|---|
| `app.py` | Interface: Home, Analytics, History and Settings pages |
| `live.py` | Runs detection and tracking on each frame |
| `camera.py` | Opens the webcam and reads the newest frame on a background thread |
| `detect.py` | Matches class names to model IDs; standalone detection test |
| `tracking.py` | ByteTrack with checkout-specific confirmation |
| `cart.py` | Counts each tracking ID once; handles removal |
| `billing.py` | Builds the bill, totals it and saves the receipt |
| `prices.py` | Sample price list in INR |
| `ui.py`, `styles.css` | Visual components and styling |
| `webcam_test.py` | Checks the webcam without detection |
| `tests/` | Automated tests |

## Key design points

### Detection
Default settings are confidence 0.50 and input size 480. Both can be changed in
Settings, along with the camera index, model weights and class filter.

### Tracking and confirmation
An object must be detected in 3 frames before it can enter the cart. It is
labelled with the class detected most often for that tracking ID. This filters
one-frame false detections and reduces errors from a label that flickers.

### Camera reading
A background thread keeps only the newest frame, so that detection does not run
on old frames waiting in the camera driver's queue.

### Cart
- Each tracking ID adds one unit.
- Items stay in the cart after leaving the camera view.
- Removing a unit does not let the same tracking ID add it again.
- Checkout clears the cart.

### Billing
Prices use Python's `Decimal` type to avoid floating-point rounding errors.
Each receipt has a unique ID and an Indian Standard Time timestamp, and is saved
in `src/bills/`. Checkout is refused if the cart is empty or an item has no price.

## Limitations

- Recognises categories, not brands or sizes.
- An item can be counted twice if tracking is lost or the camera is restarted.
- A wrong object held steadily in view can still be added.
- No payment gateway.
- The cart lasts only for the current browser session.

## Future scope

- Train on a custom grocery product dataset.
- Add digital payment.
- Store transactions in a database.
- Add a weighing sensor to verify items.
