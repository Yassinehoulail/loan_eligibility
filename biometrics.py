"""Face-verification helpers for the loan application's identity step.

This module deliberately fails closed.  If the face engine, image quality, or
anti-spoofing check is unavailable, the caller receives a manual-review result
instead of an automatic match.

The implementation uses DeepFace lazily so the rest of the application can
still start when the optional biometric stack has not been installed yet.
DeepFace provides the ArcFace embedding model, RetinaFace detector, cosine
distance, and optional anti-spoofing flag used here.
"""

from __future__ import annotations

import base64
import binascii
import io
import math
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np


MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "retinaface"
DISTANCE_METRIC = "cosine"
ARCFACE_COSINE_THRESHOLD = 0.68
# The calibrated threshold is kept fixed for every document age. Distances
# above it enter a manual-review band instead of being forced into a refusal.
AUTO_MATCH_THRESHOLD = ARCFACE_COSINE_THRESHOLD
NON_MATCH_THRESHOLD = ARCFACE_COSINE_THRESHOLD + 0.05
MAX_CAPTURE_BYTES = 8 * 1024 * 1024
MAX_PDF_PAGES = 8
MIN_LIVENESS_FRAMES = 6
MAX_LIVENESS_FRAMES = 12
MIN_HEAD_MOVEMENT = 0.08

VERIFIED = "VERIFIED"
MANUAL_REVIEW_REQUIRED = "MANUAL_REVIEW_REQUIRED"
NOT_VERIFIED = "NOT_VERIFIED"


class BiometricError(Exception):
    """A safe, user-facing biometric processing error."""


class SpoofDetectedError(BiometricError):
    """The liveness engine explicitly detected a likely presentation attack."""


class AmbiguousFaceError(BiometricError):
    """No single face can be selected safely."""


def _load_cv2():
    try:
        import cv2
    except ImportError as error:  # pragma: no cover - depends on environment
        raise BiometricError("The image-processing engine is not installed.") from error
    return cv2


def _load_deepface():
    try:
        from deepface import DeepFace
    except ImportError as error:  # pragma: no cover - depends on environment
        raise BiometricError(
            "The biometric engine is unavailable. The application requires manual review."
        ) from error
    return DeepFace


def _quiet_deepface_call(function, *args, **kwargs):
    """Keep DeepFace's progress/log output out of Windows' legacy console."""
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return function(*args, **kwargs)


def decode_capture_data_url(data_url: str) -> np.ndarray:
    """Decode a browser camera data URL into an OpenCV BGR image."""
    if not isinstance(data_url, str) or not data_url or "," not in data_url:
        raise BiometricError("The camera capture is missing or invalid.")

    header, encoded = data_url.split(",", 1)
    if not header.startswith("data:image/") or ";base64" not in header:
        raise BiometricError("The camera capture must be a base64 image.")

    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise BiometricError("The camera capture could not be decoded.") from error

    if not raw or len(raw) > MAX_CAPTURE_BYTES:
        raise BiometricError("The camera capture must be smaller than 8 MB.")

    cv2 = _load_cv2()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise BiometricError("The camera capture is not a readable image.")
    return image


def save_image(image: np.ndarray, target_path: Path) -> None:
    cv2 = _load_cv2()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise BiometricError("The image could not be saved for verification.")


def _render_document_pages(document_path: Path) -> list[np.ndarray]:
    """Load an image or render each page of a PDF into BGR images."""
    cv2 = _load_cv2()
    suffix = document_path.suffix.lower()
    if suffix != ".pdf":
        image = cv2.imread(str(document_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise BiometricError("The identity document is not a readable image.")
        return [image]

    try:
        import fitz
    except ImportError as error:  # pragma: no cover - depends on environment
        raise BiometricError("PDF processing is unavailable. The document needs manual review.") from error

    pages: list[np.ndarray] = []
    try:
        pdf = fitz.open(str(document_path))
        for page in pdf[:MAX_PDF_PAGES]:
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
            array = np.frombuffer(pixmap.samples, dtype=np.uint8)
            image = array.reshape(pixmap.height, pixmap.width, pixmap.n)
            if pixmap.n == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            pages.append(image)
        pdf.close()
    except Exception as error:
        raise BiometricError("The identity PDF could not be rendered.") from error

    if not pages:
        raise BiometricError("The identity PDF contains no readable pages.")
    return pages


def _detect_faces(image: np.ndarray) -> tuple[list[dict[str, Any]], str]:
    """Detect faces without card coordinates, preferring a fast local detector.

    OpenCV is used first for document portrait extraction so a first visit does
    not block while downloading a large detector model. DeepFace/RetinaFace is
    the fallback for layouts that OpenCV cannot detect; RetinaFace remains the
    detector used by the live biometric verification path.
    """
    cv2 = _load_cv2()
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if not classifier.empty():
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected = classifier.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(48, 48))
        if len(detected):
            return [
                {"x": int(x), "y": int(y), "w": int(w), "h": int(h), "confidence": 0.0}
                for x, y, w, h in detected
            ], "opencv"

    try:
        DeepFace = _load_deepface()
        detected = _quiet_deepface_call(
            DeepFace.extract_faces,
            img_path=image,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            align=True,
            anti_spoofing=False,
        )
        faces = []
        for item in detected or []:
            area = item.get("facial_area") or {}
            width = int(area.get("w", 0))
            height = int(area.get("h", 0))
            confidence = float(item.get("confidence", 0.0) or 0.0)
            page_area = image.shape[0] * image.shape[1]
            plausible_area = width * height <= page_area * 0.5
            if width > 0 and height > 0 and confidence > 0.1 and plausible_area:
                faces.append(
                    {
                        "x": int(area.get("x", 0)),
                        "y": int(area.get("y", 0)),
                        "w": width,
                        "h": height,
                        "confidence": confidence,
                    }
                )
        if faces:
            return faces, DETECTOR_BACKEND
    except Exception:
        # The OpenCV fallback keeps local tests and low-resource development
        # environments usable. It never bypasses the DeepFace verification step.
        pass

    return [], "none"


def image_quality(image: np.ndarray) -> dict[str, Any]:
    """Return conservative quality signals used before biometric matching.

    Quality is evaluated independently of age. It combines resolution,
    contrast, exposure clipping, and blur so an old or degraded identity card
    can be routed to review instead of being treated as a confident mismatch.
    """
    cv2 = _load_cv2()
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    size_ok = min(width, height) >= 80
    brightness_ok = 25 <= brightness <= 235
    contrast_ok = contrast >= 12
    sharpness_ok = sharpness >= 8
    dark_clipped = float(np.mean(gray <= 8))
    bright_clipped = float(np.mean(gray >= 247))
    clipping_ok = dark_clipped <= 0.35 and bright_clipped <= 0.35
    score = 100
    if not size_ok:
        score -= 30
    if not brightness_ok:
        score -= 20
    if not contrast_ok:
        score -= 20
    if not sharpness_ok:
        score -= 20
    if not clipping_ok:
        score -= 15
    warnings = []
    if not size_ok:
        warnings.append("face_too_small")
    if not brightness_ok:
        warnings.append("lighting_out_of_range")
    if not contrast_ok:
        warnings.append("low_contrast")
    if not sharpness_ok:
        warnings.append("image_may_be_blurry")
    if not clipping_ok:
        warnings.append("exposure_clipping")
    return {
        "width": width,
        "height": height,
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharpness, 1),
        "dark_clipped_fraction": round(dark_clipped, 4),
        "bright_clipped_fraction": round(bright_clipped, 4),
        "score": max(0, score),
        "ok": bool(size_ok and brightness_ok and contrast_ok and sharpness_ok and clipping_ok),
        "warnings": warnings,
    }


def _crop_face(image: np.ndarray, face: dict[str, Any], margin_ratio: float = 0.35) -> np.ndarray:
    height, width = image.shape[:2]
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(width, x + w + margin_x)
    bottom = min(height, y + h + margin_y)
    return image[top:bottom, left:right]


def extract_identity_portrait(document_path: Path, output_path: Path) -> dict[str, Any]:
    """Find and save the most prominent face in a CIN PDF or image.

    No card-specific coordinates are used. When multiple portraits are found,
    the principal portrait is selected by prominence (face area) and image
    quality, which supports both the newer two-portrait layout and the older
    single-portrait layout.
    """
    pages = _render_document_pages(document_path)
    candidates: list[dict[str, Any]] = []
    detector_used = "none"
    for page_number, image in enumerate(pages, start=1):
        faces, detector = _detect_faces(image)
        detector_used = detector if detector != "none" else detector_used
        for face in faces:
            crop = _crop_face(image, face)
            quality = image_quality(crop)
            area = face["w"] * face["h"]
            quality_bonus = 1.0 if quality["ok"] else 0.7
            candidates.append(
                {
                    "page": page_number,
                    "face": face,
                    "crop": crop,
                    "quality": quality,
                    "score": area * quality_bonus,
                }
            )

    if not candidates:
        raise BiometricError(
            "No face was detected in the identity document. Upload a clear CIN photo or PDF."
        )

    selected = max(candidates, key=lambda item: item["score"])
    if not selected["quality"]["ok"]:
        raise BiometricError(
            "The portrait extracted from the identity document is too small, dark, or blurry."
        )
    save_image(selected["crop"], output_path)
    return {
        "status": "ready",
        "page": selected["page"],
        "face_count": len(candidates),
        "detector": detector_used,
        "quality": selected["quality"],
    }


def classify_distance(distance: float) -> str:
    """Classify a cosine distance using fixed, age-independent boundaries."""
    if not math.isfinite(distance):
        return MANUAL_REVIEW_REQUIRED
    if distance <= AUTO_MATCH_THRESHOLD:
        return VERIFIED
    if distance >= NON_MATCH_THRESHOLD:
        return NOT_VERIFIED
    return MANUAL_REVIEW_REQUIRED


def cosine_distance(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate cosine distance for two finite face embeddings."""
    first = np.asarray(first, dtype=np.float32)
    second = np.asarray(second, dtype=np.float32)
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0 or not math.isfinite(denominator):
        raise BiometricError("The face embeddings could not be calculated.")
    distance = float(1 - np.dot(first, second) / denominator)
    if not math.isfinite(distance):
        raise BiometricError("The face comparison was inconclusive.")
    return distance


def _extract_aligned_face(
    image_path: Path,
    anti_spoofing: bool,
    enforce_quality: bool = True,
    select_largest: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect, align, and score one face.

    Identity-card portraits can contain a second, small security portrait in
    the same crop. The caller may select the largest detected face when the
    other faces are clearly smaller; equally sized faces remain ambiguous.
    """
    DeepFace = _load_deepface()
    try:
        faces = _quiet_deepface_call(
            DeepFace.extract_faces,
            img_path=str(image_path),
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=True,
            align=True,
            color_face="rgb",
            normalize_face=False,
            anti_spoofing=anti_spoofing,
        )
    except Exception as error:
        if error.__class__.__name__ == "SpoofDetected":
            raise SpoofDetectedError("The liveness check detected a possible presentation attack.") from error
        raise BiometricError("A face could not be detected reliably.") from error

    if not faces:
        raise BiometricError("A face could not be detected reliably.")
    if len(faces) != 1 and not select_largest:
        raise AmbiguousFaceError("The image must contain exactly one face.")
    if select_largest and len(faces) > 1:
        ranked_faces = sorted(
            faces,
            key=lambda item: int((item.get("facial_area") or {}).get("w", 0))
            * int((item.get("facial_area") or {}).get("h", 0)),
            reverse=True,
        )
        largest_area = int((ranked_faces[0].get("facial_area") or {}).get("w", 0)) * int(
            (ranked_faces[0].get("facial_area") or {}).get("h", 0)
        )
        second_area = int((ranked_faces[1].get("facial_area") or {}).get("w", 0)) * int(
            (ranked_faces[1].get("facial_area") or {}).get("h", 0)
        )
        if largest_area <= 0 or second_area >= largest_area * 0.5:
            raise AmbiguousFaceError("The image must contain one clearly dominant face.")
        face_result = ranked_faces[0]
    else:
        face_result = faces[0]
    if anti_spoofing and not face_result.get("is_real", False):
        raise SpoofDetectedError("The liveness check did not confirm a real face.")
    aligned = _face_image_from_result(face_result)
    quality = image_quality(aligned)
    if enforce_quality and not quality["ok"]:
        raise BiometricError("The face image quality is insufficient for a reliable comparison.")
    return aligned, quality


def _embedding_for_aligned_face(DeepFace, aligned_face: np.ndarray) -> np.ndarray:
    representation = _quiet_deepface_call(
        DeepFace.represent,
        img_path=aligned_face,
        model_name=MODEL_NAME,
        detector_backend="skip",
        enforce_detection=False,
        align=False,
        # DeepFace's ArcFace cosine threshold is calibrated with its default
        # "base" input normalization. Keep that pairing consistent.
        normalization="base",
        anti_spoofing=False,
        max_faces=1,
    )
    if not representation or not representation[0].get("embedding"):
        raise BiometricError("The face embedding could not be calculated.")
    return np.asarray(representation[0]["embedding"], dtype=np.float32)


def _dominant_face(faces: list[dict[str, Any]]) -> dict[str, Any]:
    """Select a clearly dominant face while rejecting equally sized faces."""
    if not faces:
        raise BiometricError("A face could not be detected reliably.")
    if len(faces) == 1:
        return faces[0]
    ranked = sorted(
        faces,
        key=lambda item: int((item.get("facial_area") or {}).get("w", 0))
        * int((item.get("facial_area") or {}).get("h", 0)),
        reverse=True,
    )
    largest_area = int((ranked[0].get("facial_area") or {}).get("w", 0)) * int(
        (ranked[0].get("facial_area") or {}).get("h", 0)
    )
    second_area = int((ranked[1].get("facial_area") or {}).get("w", 0)) * int(
        (ranked[1].get("facial_area") or {}).get("h", 0)
    )
    if largest_area <= 0 or second_area >= largest_area * 0.5:
        raise AmbiguousFaceError("The liveness sequence must contain one clearly dominant face.")
    return ranked[0]


def _head_position_from_face(face_result: dict[str, Any]) -> float:
    """Return nose position relative to the eye line using RetinaFace landmarks."""
    area = face_result.get("facial_area") or {}
    left_eye = area.get("left_eye")
    right_eye = area.get("right_eye")
    nose = area.get("nose")
    if not left_eye or not right_eye or not nose:
        raise BiometricError("Face landmarks were not detected in every liveness frame.")
    first_eye = np.asarray(left_eye, dtype=np.float32)
    second_eye = np.asarray(right_eye, dtype=np.float32)
    nose_point = np.asarray(nose, dtype=np.float32)
    eye_left, eye_right = sorted((first_eye, second_eye), key=lambda point: float(point[0]))
    eye_distance = float(np.linalg.norm(eye_right - eye_left))
    if eye_distance < 1:
        raise BiometricError("The face landmarks are too close to measure liveness.")
    eye_midpoint = (eye_left + eye_right) / 2
    return float((nose_point[0] - eye_midpoint[0]) / eye_distance)


def _landmark_liveness_metrics(positions: list[float]) -> dict[str, Any]:
    """Evaluate temporal head movement from normalized landmark positions."""
    if len(positions) < MIN_LIVENESS_FRAMES:
        raise BiometricError("The camera must provide a short liveness sequence.")
    movement = max(positions) - min(positions)
    if movement < MIN_HEAD_MOVEMENT:
        raise BiometricError("Please turn your head slowly to one side and back, then try again.")
    return {
        "method": "retinaface_landmarks",
        "frames": len(positions),
        "head_movement": round(movement, 4),
        "passed": True,
    }


def validate_landmark_liveness(frames: list[np.ndarray], challenge: str) -> dict[str, Any]:
    """Require measurable head movement across several webcam frames.

    Landmarks are used for temporal presence only. Identity is still checked
    separately with the ArcFace embedding in ``verify_face_pair``.
    """
    if len(frames) < MIN_LIVENESS_FRAMES or len(frames) > MAX_LIVENESS_FRAMES:
        raise BiometricError("The camera must provide a valid liveness sequence.")
    if "turn" not in (challenge or "").lower():
        raise BiometricError("The liveness challenge is invalid. Please start again.")
    DeepFace = _load_deepface()
    positions: list[float] = []
    for frame in frames:
        try:
            detected = _quiet_deepface_call(
                DeepFace.extract_faces,
                img_path=frame,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=True,
                align=False,
                color_face="rgb",
                normalize_face=False,
                anti_spoofing=False,
            )
        except Exception as error:
            raise BiometricError("A face was not detected in every liveness frame.") from error
        positions.append(_head_position_from_face(_dominant_face(detected or [])))
    return _landmark_liveness_metrics(positions)


def verify_face_pair(
    identity_portrait_path: Path,
    capture_path: Path,
    liveness_frames: list[np.ndarray] | None = None,
    liveness_challenge: str = "",
) -> dict[str, Any]:
    """Verify a live capture while preserving liveness and failing closed.

    The model threshold is fixed for every document age. Clear matches become
    ``VERIFIED``; clear mismatches become ``NOT_VERIFIED``; distances in the
    uncertainty band become ``MANUAL_REVIEW_REQUIRED``.
    """
    try:
        if not liveness_frames:
            raise BiometricError("A liveness sequence is required before face verification.")
        liveness = validate_landmark_liveness(liveness_frames, liveness_challenge)
        DeepFace = _load_deepface()
        identity_face, identity_quality = _extract_aligned_face(
            identity_portrait_path,
            anti_spoofing=False,
            enforce_quality=False,
            select_largest=True,
        )
        live_face, live_quality = _extract_aligned_face(
            capture_path,
            anti_spoofing=True,
            select_largest=True,
        )
        first = _embedding_for_aligned_face(DeepFace, identity_face)
        second = _embedding_for_aligned_face(DeepFace, live_face)
        distance = cosine_distance(first, second)
        status = classify_distance(distance)
        similarity = max(0.0, min(1.0, 1.0 - distance))
        messages = {
            VERIFIED: "Face match and liveness checks passed.",
            NOT_VERIFIED: "The live face does not match the portrait closely enough.",
            MANUAL_REVIEW_REQUIRED: "The face comparison is inconclusive and needs manual review.",
        }
        return {
            "status": status,
            "verified": status == VERIFIED,
            "similarity": round(similarity, 4),
            "distance": round(distance, 4),
            "threshold": ARCFACE_COSINE_THRESHOLD,
            "auto_match_threshold": AUTO_MATCH_THRESHOLD,
            "non_match_threshold": NON_MATCH_THRESHOLD,
            "model": MODEL_NAME,
            "detector": DETECTOR_BACKEND,
            "distance_metric": DISTANCE_METRIC,
            "anti_spoofing": True,
            "quality": {"identity": identity_quality, "live": live_quality, "liveness": liveness},
            "message": messages[status],
        }
    except SpoofDetectedError as error:
        return _not_verified_result(str(error), anti_spoofing=True)
    except AmbiguousFaceError as error:
        return _manual_result(str(error), anti_spoofing=True)
    except BiometricError as error:
        return _manual_result(str(error), anti_spoofing=False)
    except Exception:
        # Do not expose model paths, stack traces, or personal data to applicants.
        return _manual_result(
            "The biometric service could not complete the check. Manual review is required.",
            anti_spoofing=False,
        )


def embedding_for_evaluation(image_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Create an aligned ArcFace embedding for an offline evaluation image.

    Offline evaluation intentionally does not run liveness because a static
    test image cannot prove presence. Liveness must still be enabled in the
    live application path above.
    """
    DeepFace = _load_deepface()
    aligned, quality = _extract_aligned_face(
        image_path,
        anti_spoofing=False,
        enforce_quality=False,
    )
    return _embedding_for_aligned_face(DeepFace, aligned), quality


def _face_image_from_result(face_result: dict[str, Any]) -> np.ndarray:
    cv2 = _load_cv2()
    face = np.asarray(face_result["face"])
    if face.dtype != np.uint8:
        face = np.clip(face * 255 if face.max(initial=0) <= 1 else face, 0, 255).astype(np.uint8)
    if face.ndim == 3 and face.shape[2] == 3:
        return cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
    return face


def _manual_result(message: str, anti_spoofing: bool, **extra: Any) -> dict[str, Any]:
    return {
        "status": MANUAL_REVIEW_REQUIRED,
        "verified": False,
        "anti_spoofing": anti_spoofing,
        "model": MODEL_NAME,
        "detector": DETECTOR_BACKEND,
        "distance_metric": DISTANCE_METRIC,
        "message": message,
        **extra,
    }


def _not_verified_result(message: str, anti_spoofing: bool, **extra: Any) -> dict[str, Any]:
    return {
        "status": NOT_VERIFIED,
        "verified": False,
        "anti_spoofing": anti_spoofing,
        "model": MODEL_NAME,
        "detector": DETECTOR_BACKEND,
        "distance_metric": DISTANCE_METRIC,
        "message": message,
        **extra,
    }
