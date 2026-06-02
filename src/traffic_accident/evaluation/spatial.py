"""Hybrid spatial localization helper using model output, bboxes, and flow magnitudes."""

from __future__ import annotations


def _clamp01(value: float) -> float:
    return max(0.0, min(float(value), 1.0))


def _bbox_center_normalized(box, img_w: int | None = None, img_h: int | None = None) -> tuple[float, float] | None:
    x1, y1, x2, y2 = [float(value) for value in box]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.0:
        return _clamp01(cx), _clamp01(cy)

    if img_w and img_h and img_w > 0 and img_h > 0:
        return _clamp01(cx / img_w), _clamp01(cy / img_h)

    return None


def predict_spatial_location(spatial_pred, bboxes=None, flow_mags=None, img_w: int | None = None, img_h: int | None = None) -> tuple[float, float]:
    fallback = (_clamp01(float(spatial_pred[0])), _clamp01(float(spatial_pred[1])))
    if not bboxes:
        return fallback

    if flow_mags:
        best_key = max(flow_mags, key=flow_mags.get)
        try:
            normalized = _bbox_center_normalized(bboxes[int(best_key)], img_w=img_w, img_h=img_h)
            if normalized is not None:
                return normalized
        except (IndexError, ValueError, TypeError):
            pass

    normalized = _bbox_center_normalized(bboxes[0], img_w=img_w, img_h=img_h)
    return normalized if normalized is not None else fallback
