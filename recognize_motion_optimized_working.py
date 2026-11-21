
import cv2
import argparse
import os
import glob
import tempfile
import time
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.yolo.data.augment import LetterBox
from paddleocr import PaddleOCR
MODEL_PATH = "model.pt"



def create_models():
    """Load YOLO, accurate OCR, and lightweight mobile OCR."""

    import torch
    from paddlex.inference import create_predictor

    torch.set_num_threads(4)

    model = YOLO(MODEL_PATH)

    # Existing accurate OCR pipeline
    ocr = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False
    )

    # Lightweight OCR recognition model
    mobile_ocr = create_predictor(
        model_name="en_PP-OCRv5_mobile_rec",
        device="cpu"
    )

    print("Accurate OCR and mobile OCR loaded successfully.")

    return model, ocr, mobile_ocr





def predict_frame(model, frame, image_path=None):
    """Run YOLO, return its annotated image and plate coordinates."""
    temporary_path = None

    try:
        if image_path is not None:
            prediction_source = image_path
        else:
            temp_file = tempfile.NamedTemporaryFile(
                suffix=".jpg", delete=False
            )
            temporary_path = temp_file.name
            temp_file.close()

            if not cv2.imwrite(temporary_path, frame):
                raise RuntimeError("Could not save temporary frame.")

            prediction_source = temporary_path

        model.predict(
            source=prediction_source,
            save=True,
            save_txt=True,
            project="runs/detect",
            name="recognize_output",
            exist_ok=True,
            verbose=False
        )

        annotated_path = os.path.join(
            "runs", "detect", "recognize_output",
            os.path.basename(prediction_source)
        )

        annotated_frame = cv2.imread(annotated_path)
        if annotated_frame is None:
            annotated_frame = frame.copy()

        # YOLO label format: class, center_x, center_y, width, height
        label_path = os.path.join(
            "runs", "detect", "recognize_output", "labels",
            os.path.splitext(os.path.basename(prediction_source))[0]
            + ".txt"
        )

        plate_boxes = []
        height, width = frame.shape[:2]

        if os.path.isfile(label_path):
            with open(label_path, "r", encoding="utf-8") as label_file:
                for line in label_file:
                    values = line.strip().split()

                    if len(values) < 5:
                        continue

                    _, cx, cy, bw, bh = map(float, values[:5])

                    x1 = max(0, int((cx - bw / 2) * width))
                    y1 = max(0, int((cy - bh / 2) * height))
                    x2 = min(width, int((cx + bw / 2) * width))
                    y2 = min(height, int((cy + bh / 2) * height))

                    if x2 > x1 and y2 > y1:
                        plate_boxes.append((x1, y1, x2, y2))

        if not plate_boxes:
            print("No plate coordinates found in:", label_path)

        return annotated_frame, plate_boxes

    finally:
        if temporary_path and os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass



def run_ocr(ocr, frame):
    """Recognize text using the installed PaddleOCR API."""
    try:
        results = ocr.predict(frame)
        recognized_text = []

        if results:
            for result in results:
                # New PaddleOCR versions return dictionaries containing
                # recognized text in the "rec_texts" field.
                if isinstance(result, dict):
                    texts = result.get("rec_texts", [])
                    recognized_text.extend(
                        text.strip()
                        for text in texts
                        if isinstance(text, str) and text.strip()
                    )
                # Some versions expose result data through json.
                elif hasattr(result, "json"):
                    data = result.json
                    if callable(data):
                        data = data()

                    if isinstance(data, dict):
                        data = data.get("res", data)
                        if isinstance(data, dict):
                            texts = data.get("rec_texts", [])
                            recognized_text.extend(
                                text.strip()
                                for text in texts
                                if isinstance(text, str) and text.strip()
                            )

        if recognized_text:
            print(
                "Recognized text:",
                " ".join(recognized_text).encode(
                    "ascii", errors="backslashreplace"
                ).decode("ascii")
            )
        else:
            print("OCR did not recognize readable text.")

        return recognized_text

    except Exception as exc:
        print("OCR failed:", exc)
        return []




def process_video(source, output_filename, model, ocr, mobile_ocr):
    """
    Process every frame for smooth playback and run YOLO every
    three frames.

    Only display modern Lebanese plates matching:
        One Latin letter followed by 3 to 7 digits.

    A plate is displayed only after the same valid candidate is
    detected in at least three separate OCR readings.

    Includes timing measurements for YOLO, OCR, initialization,
    other processing, and total runtime.
    """

    import tempfile
    import re
    import time
    from collections import Counter
    from ultralytics.yolo.utils.checks import check_imgsz

    function_start_time = time.perf_counter()

    # Timing counters.
    yolo_seconds = 0.0
    ocr_seconds = 0.0
    yolo_setup_seconds = 0.0
    video_write_seconds = 0.0

    if isinstance(source, int):
        print("Webcam processing is not implemented in this version.")
        return

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Cannot open video:", source)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 20.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sample_step = 4

    # Quality and confirmation settings.
    min_plate_width = 100
    min_plate_height = 25
    min_blur_score = 60.0
    max_ocr_attempts = 8
    min_matching_readings = 3

    out = cv2.VideoWriter(
        output_filename,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not out.isOpened():
        print("Could not create output video:", output_filename)
        cap.release()
        return

    frame_number = 0
    sampled_count = 0
    detection_count = 0
    ocr_count = 0
    mobile_ocr_count = 0
    accurate_ocr_count = 0
    reused_count = 0
    blurry_rejected = 0
    small_rejected = 0
    invalid_ocr_rejected = 0
    confirmed_count = 0

    tracks = []
    next_track_id = 1
    track_detection_counts = {}
    track_max_age = 10

    # Event-level duplicate suppression.
    confirmed_plate_events = {}
    unique_plate_events = 0
    duplicate_events_suppressed = 0
    duplicate_window_seconds = 10.0
    iou_threshold = 0.30

    def calculate_iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        intersection = (
            max(0, ix2 - ix1) * max(0, iy2 - iy1)
        )

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - intersection

        return intersection / union if union > 0 else 0.0

    def extract_plate_candidates(text):
        """
        Extract candidates matching one letter followed by
        3 to 7 digits. Extra OCR text is ignored.
        """
        if not isinstance(text, str):
            return []

        text = text.upper()

        pattern = r"(?<![A-Z0-9])([A-Z])\s*(\d{3,7})(?!\d)"

        matches = re.findall(pattern, text)

        candidates = []
        for letter, digits in matches:
            candidate = letter + digits

            if candidate not in candidates:
                candidates.append(candidate)

        return candidates

    def calculate_blur_score(crop):
        """Higher Laplacian variance usually indicates sharper edges."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    
    fallback_no_candidate = 0
    fallback_low_confidence = 0
    fallback_periodic_only = 0

    diagnostic_folder = "ocr_problem_crops"
    os.makedirs(diagnostic_folder, exist_ok=True)
    diagnostic_crop_count = 0

    def save_problem_crop(crop, track, mobile_text, confidence):
        nonlocal diagnostic_crop_count

        diagnostic_crop_count += 1

        filename = (
            f"track_{track['id']}_"
            f"attempt_{track['ocr_attempts']}_"
            f"crop_{diagnostic_crop_count:03d}"
        )

        image_path = os.path.join(
            diagnostic_folder,
            filename + ".jpg"
        )

        text_path = os.path.join(
            diagnostic_folder,
            filename + ".txt"
        )

        cv2.imwrite(image_path, crop)

        with open(text_path, "w", encoding="utf-8") as file:
            file.write(f"Track ID: {track['id']}\n")
            file.write(f"OCR attempt: {track['ocr_attempts']}\n")
            file.write(f"Mobile OCR text: {mobile_text}\n")
            file.write(f"Mobile confidence: {confidence:.4f}\n")

    def recognize_plate(crop, track):
        nonlocal ocr_count, ocr_seconds
        nonlocal mobile_ocr_count, accurate_ocr_count
        nonlocal fallback_no_candidate
        nonlocal fallback_low_confidence
        nonlocal fallback_periodic_only

        ocr_count += 1
        ocr_start_time = time.perf_counter()

        try:
            mobile_ocr_count += 1

            mobile_results = list(mobile_ocr.predict(crop))
            mobile_text = ""
            mobile_confidence = 0.0

            for result in mobile_results:
                data = result.json if hasattr(result, "json") else result

                if callable(data):
                    data = data()

                if isinstance(data, dict):
                    data = data.get("res", data)
                    mobile_text = str(data.get("rec_text", ""))
                    mobile_confidence = float(
                        data.get("rec_score", 0.0)
                    )

            mobile_candidates = extract_plate_candidates(
                mobile_text
            )

            # Save crops where mobile OCR found no valid plate.
            if not mobile_candidates:
                save_problem_crop(
                    crop,
                    track,
                    mobile_text,
                    mobile_confidence
                )

            # Periodically verify mobile readings with the
            # accurate OCR pipeline.
            verification_due = (track["ocr_attempts"] % 6 == 0)

            use_accurate_ocr = (
                not mobile_candidates
                or mobile_confidence < 0.85
                or verification_due
            )

            if not use_accurate_ocr:
                return mobile_text.strip()

            if not mobile_candidates:
                fallback_no_candidate += 1

            if mobile_confidence < 0.85:
                fallback_low_confidence += 1

            if (
                verification_due
                and mobile_candidates
                and mobile_confidence >= 0.85
            ):
                fallback_periodic_only += 1

            accurate_ocr_count += 1
            accurate_result = run_ocr(ocr, crop)

            if isinstance(accurate_result, str):
                accurate_text = accurate_result.strip()
            elif accurate_result:
                accurate_text = " ".join(
                    str(item) for item in accurate_result
                ).strip()
            else:
                accurate_text = ""

            accurate_candidates = extract_plate_candidates(
                accurate_text
            )

            # Prefer the accurate model when it finds a
            # valid plate.
            if accurate_candidates:
                return accurate_text

            # Otherwise retain a valid mobile reading.
            if mobile_candidates:
                return mobile_text.strip()

            return accurate_text

        except Exception as exc:
            print("Hybrid OCR error:", exc)
            return ""

        finally:
            ocr_seconds += (
                time.perf_counter() - ocr_start_time
            )


    def try_recognize_track(track, frame):
        """
        Recognize plates using repeated OCR readings,
        prefix-aware validation, and delayed confirmation.
        """
        nonlocal blurry_rejected, small_rejected
        nonlocal confirmed_count, reused_count
        nonlocal unique_plate_events, duplicate_events_suppressed
        nonlocal invalid_ocr_rejected

        if track["confirmed"]:
            reused_count += 1
            return

        confirmation_delay = 1

        # Preserve the existing selective OCR retry limits.
        allowed_attempts = (
            12 if track["candidates"] else max_ocr_attempts
        )

        # Permit a small extension for a candidate that
        # already has enough votes but needs more observations.
        pending_confirmation = any(
            count >= min_matching_readings
            for count in track["candidates"].values()
        )

        if pending_confirmation:
            allowed_attempts = max(allowed_attempts, 14)

        if track["ocr_attempts"] >= allowed_attempts:
            return

        x1, y1, x2, y2 = track["box"]
        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            return

        crop_height, crop_width = crop.shape[:2]

        if (
            crop_width < min_plate_width
            or crop_height < min_plate_height
        ):
            small_rejected += 1
            return

        blur_score = calculate_blur_score(crop)

        if blur_score < min_blur_score:
            blurry_rejected += 1
            return

        track["ocr_attempts"] += 1
        observation_number = track["ocr_attempts"]

        reading = recognize_plate(crop, track)
        candidates = extract_plate_candidates(reading)

        if not candidates:
            invalid_ocr_rejected += 1
        else:
            for candidate in candidates:
                track["candidates"][candidate] += 1

                if (
                    track["candidates"][candidate]
                    >= min_matching_readings
                    and candidate not in track["first_eligible_at"]
                ):
                    track["first_eligible_at"][candidate] = (
                        observation_number
                    )

        eligible_candidates = []

        for candidate, count in track["candidates"].items():
            if count < min_matching_readings:
                continue

            longer_observed = any(
                other != candidate
                and other.startswith(candidate)
                and len(other) > len(candidate)
                for other in track["candidates"]
            )

            if longer_observed:
                continue

            eligible_since = track["first_eligible_at"][candidate]

            if (
                observation_number - eligible_since
                < confirmation_delay
            ):
                continue

            eligible_candidates.append((candidate, count))

        if not eligible_candidates:
            return

        best_key, best_count = max(
            eligible_candidates,
            key=lambda item: (item[1], len(item[0]))
        )

        track["text"] = best_key
        track["confirmed"] = True
        confirmed_count += 1

        # Suppress duplicate verification events within
        # a configurable window of video time.
        current_video_seconds = (
            track["last_seen"] * sample_step / fps
        )

        previous_event_time = confirmed_plate_events.get(best_key)

        if (
            previous_event_time is not None
            and current_video_seconds - previous_event_time
            < duplicate_window_seconds
        ):
            duplicate_events_suppressed += 1

            print(
                f"Duplicate event suppressed: {best_key} "
                f"(Track {track['id']})"
            )
        else:
            confirmed_plate_events[best_key] = current_video_seconds
            unique_plate_events += 1

            print(
                f"NEW PLATE EVENT: {best_key} "
                f"(Track {track['id']})"
            )

        print(
            f"Track {track['id']} confirmed plate: "
            f"{track['text']} "
            f"({best_count} matching readings)"
        )

    def draw_tracks(frame):
        for track in tracks:
            x1, y1, x2, y2 = track["box"]

            if track["confirmed"]:
                color = (0, 255, 0)
                label = track["text"]
            else:
                color = (0, 165, 255)
                label = "Checking plate..."

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA
            )

        return frame

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".jpg",
        delete=False
    )
    temp_frame_path = temp_file.name
    temp_file.close()

    try:
        predictor_overrides = model.overrides.copy()
        predictor_overrides["conf"] = 0.25
        predictor_overrides["imgsz"] = 576
        predictor_overrides.update({
            "mode": "predict",
            "save": False,
            "save_txt": False,
            "verbose": False
        })

        predictor = model.PredictorClass(
            overrides=predictor_overrides
        )

        predictor.args.imgsz = check_imgsz(
            predictor.args.imgsz,
            min_dim=2
        )

        # Measure YOLO predictor initialization.
        setup_start_time = time.perf_counter()

        predictor.setup(
            model=model.model,
            source=temp_frame_path
        )

        yolo_setup_seconds = (
            time.perf_counter() - setup_start_time
        )

        print("YOLO predictor initialized. Processing video...")

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            current_frame = frame_number
            frame_number += 1

            if current_frame % sample_step == 0:
                sampled_count += 1
                sample_index = current_frame // sample_step

                
                # Prepare the original video frame directly in memory.
                # Reproduce Ultralytics 8.0.3 image preprocessing.
                yolo_start_time = time.perf_counter()

                try:
                    prepared = LetterBox(
                        predictor.imgsz,
                        predictor.dataset.auto,
                        stride=predictor.model.stride
                    )(image=frame)

                    prepared = prepared.transpose((2, 0, 1))[::-1]
                    prepared = np.ascontiguousarray(prepared)

                    with torch.inference_mode():
                        tensor = predictor.preprocess(prepared)
                        tensor = tensor[None]

                        predictions = predictor.model(
                            tensor,
                            augment=predictor.args.augment,
                            visualize=False
                        )

                        results = predictor.postprocess(
                            predictions,
                            tensor,
                            frame
                        )

                finally:
                    yolo_seconds += (
                        time.perf_counter() - yolo_start_time
                    )


                matched_tracks = set()

                if results and len(results) > 0:
                    raw_detections = results[0]

                    if hasattr(raw_detections, "cpu"):
                        detections = raw_detections.cpu().numpy()
                    else:
                        detections = raw_detections

                    for detection in detections:
                        if len(detection) < 6:
                            continue

                        x1, y1, x2, y2 = [
                            int(value) for value in detection[:4]
                        ]
                        confidence = float(detection[4])

                        if confidence < 0.25:
                            continue

                        x1 = max(0, min(x1, width - 1))
                        y1 = max(0, min(y1, height - 1))
                        x2 = max(0, min(x2, width))
                        y2 = max(0, min(y2, height))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        # Ignore detections fully contained within
                        # the known timestamp overlay region.
                        # Coordinates refer to the original 2560x1440 video.
                        timestamp_region = (140, 0, 700, 150)

                        tx1, ty1, tx2, ty2 = timestamp_region

                        is_timestamp_detection = (
                            x1 >= tx1
                            and y1 >= ty1
                            and x2 <= tx2
                            and y2 <= ty2
                        )

                        if is_timestamp_detection:
                            continue

                        # Experimental roadside barrier filter.
                        # Coordinates refer to the original 2560x1440 video.
                        barrier_region = (0, 150, 170, 290)

                        bx1, by1, bx2, by2 = barrier_region

                        is_barrier_detection = (
                            x1 >= bx1
                            and y1 >= by1
                            and x2 <= bx2
                            and y2 <= by2
                        )

                        if is_barrier_detection:
                            continue

                        detection_count += 1
                        current_box = (x1, y1, x2, y2)

                        # Diagnostic logging only.
                        # Does not affect detection or recognition.
                        crop_width = x2 - x1
                        crop_height = y2 - y1
                        aspect_ratio = (
                            crop_width / crop_height
                            if crop_height > 0 else 0.0
                        )

                        with open(
                            "yolo_detection_diagnostics.csv",
                            "a",
                            encoding="utf-8"
                        ) as diagnostic_file:
                            diagnostic_file.write(
                                f"{current_frame},"
                                f"{confidence:.4f},"
                                f"{x1},{y1},{x2},{y2},"
                                f"{crop_width},{crop_height},"
                                f"{aspect_ratio:.3f}\n"
                            )

                        best_index = None
                        best_overlap = 0.0

                        for track_index, track in enumerate(tracks):
                            if track_index in matched_tracks:
                                continue

                            age = sample_index - track["last_seen"]

                            if age < 0 or age > track_max_age:
                                continue

                            overlap = calculate_iou(
                                current_box,
                                track["box"]
                            )

                            # Match using IoU or normalized center distance.
                            # This helps retain tracks when plates move quickly.

                            cx1 = (current_box[0] + current_box[2]) / 2
                            cy1 = (current_box[1] + current_box[3]) / 2

                            cx2 = (track["box"][0] + track["box"][2]) / 2
                            cy2 = (track["box"][1] + track["box"][3]) / 2

                            current_width = max(
                                1, current_box[2] - current_box[0]
                            )
                            current_height = max(
                                1, current_box[3] - current_box[1]
                            )

                            previous_width = max(
                                1, track["box"][2] - track["box"][0]
                            )
                            previous_height = max(
                                1, track["box"][3] - track["box"][1]
                            )

                            average_width = (
                                current_width + previous_width
                            ) / 2

                            average_height = (
                                current_height + previous_height
                            ) / 2

                            dx = abs(cx1 - cx2) / average_width
                            dy = abs(cy1 - cy2) / average_height

                            width_ratio = current_width / previous_width
                            height_ratio = current_height / previous_height

                            size_compatible = (
                                0.65 <= width_ratio <= 1.55
                                and 0.65 <= height_ratio <= 1.55
                            )

                            distance_compatible = (
                                dx <= 0.55
                                and dy <= 0.85
                                and size_compatible
                            )

                            if overlap >= iou_threshold:
                                match_score = 2.0 + overlap
                            elif distance_compatible:
                                match_score = 1.0 - (
                                    0.5 * dx + 0.5 * dy
                                )
                            else:
                                match_score = -1.0

                            if (
                                track["previous_box"] is not None
                                and track["previous_seen"] is not None
                                and 1 <= age <= 2
                                and size_compatible
                            ):
                                old_box = track["previous_box"]
                                old_seen = track["previous_seen"]
                                time_delta = track["last_seen"] - old_seen
                                if time_delta > 0:
                                    old_cx = (old_box[0] + old_box[2]) / 2
                                    old_cy = (old_box[1] + old_box[3]) / 2
                                    velocity_x = (cx2 - old_cx) / time_delta
                                    velocity_y = (cy2 - old_cy) / time_delta
                                    predicted_cx = cx2 + velocity_x * age
                                    predicted_cy = cy2 + velocity_y * age
                                    predicted_dx = (
                                        abs(cx1 - predicted_cx) / average_width
                                    )
                                    predicted_dy = (
                                        abs(cy1 - predicted_cy) / average_height
                                    )
                                    if predicted_dx <= 0.55 and predicted_dy <= 0.85:
                                        prediction_score = (
                                            1.5
                                            - 0.5 * predicted_dx
                                            - 0.5 * predicted_dy
                                        )
                                        match_score = max(
                                            match_score,
                                            prediction_score
                                        )

                            if match_score > best_overlap:
                                best_overlap = match_score
                                best_index = track_index

                        if best_index is not None:
                            track = tracks[best_index]
                            matched_tracks.add(best_index)

                            track["previous_box"] = track["box"]
                            track["previous_seen"] = track["last_seen"]
                            track["box"] = current_box
                            track["last_seen"] = sample_index
                            track_detection_counts[track["id"]] += 1

                        else:
                            track = {
                                "id": next_track_id,
                                "box": current_box,
                                "previous_box": None,
                                "previous_seen": None,
                                "text": "",
                                "confirmed": False,
                                "last_seen": sample_index,
                                "ocr_attempts": 0,
                                "candidates": Counter(),
                                "first_eligible_at": {}
                            }

                            tracks.append(track)
                            track_detection_counts[track["id"]] = 1
                            next_track_id += 1
                            matched_tracks.add(len(tracks) - 1)

                        try_recognize_track(track, frame)

                # Remove tracks that have been absent too long.
                tracks[:] = [
                    track for track in tracks
                    if sample_index - track["last_seen"]
                    <= track_max_age
                ]

                if sampled_count % 20 == 0:
                    print(
                        f"Frames sampled: {sampled_count} | "
                        f"Detections: {detection_count} | "
                        f"OCR calls: {ocr_count} | "
                        f"Confirmed tracks: {confirmed_count} | "
                        f"Invalid OCR rejected: {invalid_ocr_rejected} | "
                        f"Blurry rejected: {blurry_rejected} | "
                        f"Small rejected: {small_rejected}"
                    )
                annotated_frame = draw_tracks(frame.copy())

                write_start_time = time.perf_counter()
                out.write(annotated_frame)
                video_write_seconds += time.perf_counter() - write_start_time

    finally:
        print("CLEANUP: Starting", flush=True)

        print("CLEANUP: Releasing video capture...", flush=True)
        cap.release()
        print("CLEANUP: Video capture released", flush=True)

        print("CLEANUP: Releasing video writer...", flush=True)
        out.release()
        print("CLEANUP: Video writer released", flush=True)

        print("CLEANUP: Closing OpenCV windows...", flush=True)
        cv2.destroyAllWindows()
        print("CLEANUP: OpenCV windows closed", flush=True)

        if os.path.exists(temp_frame_path):
            os.remove(temp_frame_path)

    # Calculate total time after video cleanup.
    total_processing_seconds = (
        time.perf_counter() - function_start_time
    )

    other_seconds = max(
    	0.0,
    	total_processing_seconds
    	- yolo_seconds
    	- ocr_seconds
    	- yolo_setup_seconds
    	- video_write_seconds
    )

    def percentage(value):
        if total_processing_seconds <= 0:
            return 0.0

        return (value / total_processing_seconds) * 100
    print(
    	f"Video writing: {video_write_seconds:.2f} seconds "
    	f"({percentage(video_write_seconds):.1f}%)"
    )	

    print("\nVideo processing complete.")
    print("Original frames read:", frame_number)
    print("Sampled frames processed:", sampled_count)
    print("Output frames written:", frame_number)
    print("Plate detections:", detection_count)
    print("OCR calls:", ocr_count)
    print("Mobile OCR calls:", mobile_ocr_count)
    print("Accurate OCR fallback calls:", accurate_ocr_count)
    print("Confirmed tracks:", confirmed_count)

    print("\n========== TRACKING FRAGMENTATION ==========")

    total_tracks_created = len(track_detection_counts)

    single_detection_tracks = sum(
        1 for count in track_detection_counts.values()
        if count == 1
    )

    multiple_detection_tracks = sum(
        1 for count in track_detection_counts.values()
        if count > 1
    )

    maximum_track_detections = max(
        track_detection_counts.values(),
        default=0
    )

    print("Total tracks created:", total_tracks_created)
    print("Single-detection tracks:", single_detection_tracks)
    print("Multiple-detection tracks:", multiple_detection_tracks)
    print("Maximum detections per track:", maximum_track_detections)
    print("Unique plate events:", unique_plate_events)
    print("Duplicate events suppressed:", duplicate_events_suppressed)
    print("Invalid OCR readings rejected:", invalid_ocr_rejected)
    print("Blurry crops rejected:", blurry_rejected)
    print("Small crops rejected:", small_rejected)
    print("Cached confirmed results reused:", reused_count)
    print("Original FPS preserved:", fps)
    print("Saved processed video:", os.path.abspath(output_filename))

    print("\n========== CROP DIAGNOSTICS ==========")
    print("Problem crops saved:", diagnostic_crop_count)
    print("Crop folder:", os.path.abspath(diagnostic_folder))

    print("\n========== OCR FALLBACK DIAGNOSTICS ==========")
    print("No valid mobile candidate:", fallback_no_candidate)
    print("Low mobile confidence:", fallback_low_confidence)
    print("Periodic verification only:", fallback_periodic_only)
    print("Total accurate OCR calls:", accurate_ocr_count)

    print("\n========== PROCESSING TIME BREAKDOWN ==========")
    print(
        f"YOLO inference: {yolo_seconds:.2f} seconds "
        f"({percentage(yolo_seconds):.1f}%)"
    )
    print(
        f"OCR recognition: {ocr_seconds:.2f} seconds "
        f"({percentage(ocr_seconds):.1f}%)"
    )
    print(
        f"YOLO initialization: {yolo_setup_seconds:.2f} seconds "
        f"({percentage(yolo_setup_seconds):.1f}%)"
    )
    print(
        f"Other processing: {other_seconds:.2f} seconds "
        f"({percentage(other_seconds):.1f}%)"
    )
    print("-----------------------------------------------")
    print(
        f"TOTAL PROCESSING TIME: "
        f"{total_processing_seconds:.2f} seconds "
        f"({total_processing_seconds / 60:.2f} minutes)"
    )




def process_image(source, output_filename, model, ocr, mobile_ocr):
    """Detect plates and recognize text only inside each plate crop."""
    frame = cv2.imread(source)

    if frame is None:
        print("Failed to read the image file:", source)
        return

    print("Processing image:", os.path.abspath(source))

    annotated_frame, plate_boxes = predict_frame(
        model, frame, image_path=source
    )

    for index, (x1, y1, x2, y2) in enumerate(plate_boxes, start=1):
        # Crop the license plate from the ORIGINAL image.
        plate_crop = frame[y1:y2, x1:x2]

        if plate_crop.size == 0:
            continue

        print(f"Reading license plate {index}...")
        recognized_text = run_ocr(ocr, plate_crop)
        plate_text = " ".join(recognized_text).strip()

        if plate_text:
            # Put recognized text above the detected plate.
            text_y = max(y1 - 10, 25)

            cv2.putText(
                annotated_frame,
                plate_text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

    if cv2.imwrite(output_filename, annotated_frame):
        print("Saved annotated image to:", os.path.abspath(output_filename))
    else:
        print("ERROR: Could not save the output image.")
        return

    cv2.imshow("License Plate Recognition", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



def main():
    parser = argparse.ArgumentParser(
        description="Detect license plates in an image, video, or webcam."
    )
    parser.add_argument(
        "source",
        type=str,
        help="Webcam index or path to an image/video file"
    )
    args = parser.parse_args()

    source = args.source

    if source.isdigit():
        source = int(source)
        output_filename = "camera_output.mp4"
        model, ocr, mobile_ocr = create_models()
        process_video(source, output_filename, model, ocr, mobile_ocr)
        return

    if not os.path.isfile(source):
        print("Source file does not exist:", source)
        return

    base_name = os.path.splitext(os.path.basename(source))[0]
    extension = os.path.splitext(source)[1].lower()

    model, ocr, mobile_ocr = create_models()

    if extension in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        output_filename = f"{base_name}_processed.jpg"
        process_image(source, output_filename, model, ocr, mobile_ocr)

    elif extension in [".avi", ".mp4", ".mov", ".mkv", ".webm"]:
        output_filename = f"{base_name}_processed.mp4"
        process_video(source, output_filename, model, ocr, mobile_ocr)

    else:
        print("Unsupported file format:", extension)


if __name__ == "__main__":
    main()



