"""
services/face_service.py — Face registration and recognition service.
Uses facenet-pytorch to generate 512-dim embeddings.
Raw face images are NEVER stored — only embeddings.
"""

import logging
from typing import Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# Lazy-load heavy models to speed up app startup
_mtcnn  = None
_resnet = None
_models_failed = False


def _get_models():
    """Lazy initialise MTCNN (detector) + InceptionResnetV1 (encoder)."""
    global _mtcnn, _resnet, _models_failed
    if _models_failed:
        return None, None

    if _mtcnn is None:
        try:
            from facenet_pytorch import MTCNN, InceptionResnetV1
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _mtcnn  = MTCNN(image_size=160, margin=0, keep_all=True,
                            min_face_size=20, device=device)
            _resnet = InceptionResnetV1(pretrained="vggface2", device=device).eval()
            logger.info("FaceNet models loaded on %s", device)
        except Exception as exc:
            _models_failed = True
            logger.error("Face model init failed: %s", exc)
    return _mtcnn, _resnet


def generate_embedding(image_path: str) -> Optional[list]:
    """
    Detect the face in the image and return its 512-dim embedding vector.
    Returns None if no face is detected or an error occurs.
    The raw image is never stored anywhere by this function.
    """
    try:
        mtcnn, resnet = _get_models()
        if mtcnn is None or resnet is None:
            logger.error("Face models not available.")
            return None

        img = Image.open(image_path).convert("RGB")
        face_tensors = mtcnn(img)   # Returns tensor(s) or None

        if face_tensors is None:
            logger.warning("No face detected in: %s", image_path)
            return None

        # Take first detected face
        if face_tensors.ndim == 4:
            face_tensor = face_tensors[0].unsqueeze(0)
        else:
            face_tensor = face_tensors.unsqueeze(0)

        with torch.no_grad():
            embedding = resnet(face_tensor)

        return embedding[0].cpu().numpy().tolist()   # 512 floats
    except Exception as exc:
        logger.error("generate_embedding error: %s", exc)
        return None


def match_face(embedding: list, registered_patients: list,
               threshold: float = 0.75) -> Optional[dict]:
    """
    Compare a live embedding against all registered patients.
    Returns the best-matching patient dict or None if below threshold.

    Parameters
    ----------
    embedding           : 512-float embedding from the live frame
    registered_patients : list of Patient objects from the database
    threshold           : cosine similarity must exceed this value
    """
    try:
        query = np.array(embedding, dtype=np.float32)
        query /= np.linalg.norm(query) + 1e-10  # L2 normalise

        best_score   = 0.0
        best_patient = None

        for patient in registered_patients:
            for stored_emb in patient.embeddings:
                stored = np.array(stored_emb, dtype=np.float32)
                stored /= np.linalg.norm(stored) + 1e-10
                score = float(np.dot(query, stored))   # cosine similarity
                if score > best_score:
                    best_score   = score
                    best_patient = patient

        if best_score >= threshold and best_patient is not None:
            logger.debug("Face matched: %s (score=%.3f)", best_patient.name, best_score)
            return {"patient": best_patient, "confidence": round(best_score, 4)}

        return None   # No match above threshold
    except Exception as exc:
        logger.error("match_face error: %s", exc)
        return None


def extract_face_from_frame(frame_bgr: np.ndarray) -> Optional[list]:
    """
    Run face detection + embedding on a single OpenCV BGR frame.
    Returns a list of embedding vectors (one per detected face).
    """
    try:
        mtcnn, resnet = _get_models()
        if mtcnn is None or resnet is None:
            return []

        # OpenCV is BGR; PIL expects RGB
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        face_tensors = mtcnn(pil_img)
        if face_tensors is None:
            return []

        if face_tensors.ndim == 3:
            face_tensors = face_tensors.unsqueeze(0)

        with torch.no_grad():
            embeddings = resnet(face_tensors)

        return [e.cpu().numpy().tolist() for e in embeddings]
    except Exception as exc:
        logger.error("extract_face_from_frame error: %s", exc)
        return []
# Alias so video_analysis_service.py can call get_embedding(frame)
get_embedding = extract_face_from_frame
