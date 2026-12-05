import base64
import json
import os
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


FEATURE_TYPES = {
    "mole": "점",
    "scar": "흉터",
    "tattoo": "문신",
    "eye_shape": "눈 모양",
    "skin_mark": "피부 특징",
    "other": "기타",
}


def _image_data_url(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _safe_json_loads(value: str | None) -> dict | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _normalize_bbox(bbox: dict) -> dict:
    return {
        "x": round(float(bbox.get("x", 0.0) or 0.0), 4),
        "y": round(float(bbox.get("y", 0.0) or 0.0), 4),
        "w": round(float(bbox.get("w", 0.0) or 0.0), 4),
        "h": round(float(bbox.get("h", 0.0) or 0.0), 4),
    }


def _normalize_annotations(raw_annotations_json: str | None) -> dict | None:
    raw = _safe_json_loads(raw_annotations_json)
    if raw is None:
        return None

    annotations = []
    for index, item in enumerate(raw.get("annotations", []), start=1):
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox_norm")
        if not isinstance(bbox, dict):
            continue
        normalized_bbox = _normalize_bbox(bbox)
        if normalized_bbox["w"] <= 0 or normalized_bbox["h"] <= 0:
            continue

        feature_type = str(item.get("feature_type") or "other").strip()
        if feature_type not in FEATURE_TYPES:
            feature_type = "other"
        note = str(item.get("note") or "").strip()
        annotations.append({
            "client_id": str(item.get("client_id") or f"feature-{index}"),
            "feature_type": feature_type,
            "feature_label": FEATURE_TYPES[feature_type],
            "note": note,
            "bbox_norm": normalized_bbox,
            "grid_cells": item.get("grid_cells") if isinstance(item.get("grid_cells"), list) else [],
        })

    if not annotations:
        return None

    return {
        "schema_version": "aux_feature_annotation.v1",
        "created_at": datetime.utcnow().isoformat(),
        "grid": raw.get("grid") if isinstance(raw.get("grid"), dict) else {"cols": 10, "rows": 10},
        "image_size": raw.get("image_size") if isinstance(raw.get("image_size"), dict) else None,
        "annotations": annotations,
    }


def _fallback_profile(normalized: dict, warning: str) -> dict:
    return {
        "schema_version": "aux_feature_profile.v1",
        "profile_quality": "manual_only",
        "created_at": datetime.utcnow().isoformat(),
        "marks": [
            {
                "mark_id": item["client_id"],
                "type": item["feature_type"],
                "label": item["feature_label"],
                "location": {
                    "bbox_norm": item["bbox_norm"],
                    "grid_cells": item["grid_cells"],
                    "human_region": "unspecified",
                },
                "appearance": {
                    "summary": item["note"] or item["feature_label"],
                    "visibility": "unknown",
                },
                "description": item["note"] or item["feature_label"],
                "confidence": 0.5,
                "stability": "unknown",
            }
            for item in normalized["annotations"]
        ],
        "warnings": [warning],
    }


def build_aux_feature_profile_json(
    image_bytes: bytes,
    raw_annotations_json: str | None,
) -> str | None:
    normalized = _normalize_annotations(raw_annotations_json)
    if normalized is None:
        return None

    if not os.getenv("OPENAI_API_KEY"):
        return json.dumps(
            _fallback_profile(normalized, "OPENAI_API_KEY is not configured."),
            ensure_ascii=False,
        )

    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    prompt = (
        "You normalize admin-provided local facial feature annotations for an "
        "auxiliary face-authentication signal. Use only the supplied boxes and "
        "notes. Do not invent new features. Do not diagnose medical conditions. "
        "Features may include marks such as moles, scars, tattoos, skin marks, "
        "or local appearance traits such as droopy eyes. Return only JSON with "
        "schema_version='aux_feature_profile.v1', profile_quality, marks, and "
        "warnings. Each mark must keep the original mark_id and bbox_norm."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(normalized, ensure_ascii=False),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": _image_data_url(image_bytes),
                                "detail": "low",
                            },
                        },
                    ],
                },
            ],
            temperature=0,
        )
        content = response.choices[0].message.content or "{}"
        profile = json.loads(content)
    except Exception as exc:
        profile = _fallback_profile(normalized, f"LLM profile normalization failed: {exc}")

    profile.setdefault("schema_version", "aux_feature_profile.v1")
    profile.setdefault("created_at", datetime.utcnow().isoformat())
    profile.setdefault("source_annotations", normalized)
    return json.dumps(profile, ensure_ascii=False)


def _not_checked(reason: str) -> dict:
    return {
        "schema_version": "aux_feature_check.v1",
        "decision": "not_checked",
        "score": None,
        "checked_marks": [],
        "summary": reason,
        "risk_flags": [],
    }


def check_aux_features_with_llm(
    image_bytes: bytes,
    profile_json: str | None,
) -> dict | None:
    profile = _safe_json_loads(profile_json)
    if profile is None or not profile.get("marks"):
        return None

    if not os.getenv("OPENAI_API_KEY"):
        return _not_checked("OPENAI_API_KEY is not configured.")

    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    prompt = (
        "You compare a live face image against a stored auxiliary local-feature "
        "profile. This result is for logging and risk analysis only; it must not "
        "override the main embedding authentication. Check only the stored marks "
        "or local traits in their bbox regions. Do not invent features. Return "
        "only JSON with schema_version='aux_feature_check.v1', decision "
        "('match','partial','mismatch','unclear','not_checked'), score from 0 to "
        "1 or null, checked_marks, summary, and risk_flags. For each mark, use "
        "status 'visible','not_visible','unclear', or 'not_applicable'."
    )

    try:
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(profile, ensure_ascii=False),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": _image_data_url(image_bytes),
                                "detail": "low",
                            },
                        },
                    ],
                },
            ],
            temperature=0,
        )
        content = response.choices[0].message.content or "{}"
        result: dict[str, Any] = json.loads(content)
    except Exception as exc:
        return _not_checked(f"LLM auxiliary feature check failed: {exc}")

    result.setdefault("schema_version", "aux_feature_check.v1")
    result.setdefault("decision", "unclear")
    result.setdefault("score", None)
    result.setdefault("checked_marks", [])
    result.setdefault("summary", "")
    result.setdefault("risk_flags", [])
    return result
