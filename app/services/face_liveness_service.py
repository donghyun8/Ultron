import base64
import json
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


@dataclass
class FaceLivenessResult:
    is_live_face: bool
    decision: str
    confidence: float
    reason: str


class FaceLivenessCheckError(Exception):
    pass


def _image_data_url(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return "data:image/jpeg;base64,{}".format(encoded)


def check_live_face_with_llm(image_bytes: bytes) -> FaceLivenessResult:
    if not os.getenv("OPENAI_API_KEY"):
        raise FaceLivenessCheckError(
            "OPENAI_API_KEY is not configured. Add it to the .env file."
        )

    client = OpenAI()
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a lightweight face presentation-attack checker. "
                    "Look for signs that the face is a real live person in front "
                    "of the camera versus a printed photo, phone/tablet screen, "
                    "flat paper, replayed image, or other spoof. Return only JSON."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Classify this image. Use this exact JSON shape: "
                            "{\"is_live_face\": boolean, "
                            "\"decision\": \"live|spoof|uncertain\", "
                            "\"confidence\": number, \"reason\": string}. "
                            "If evidence is weak, choose uncertain."
                        ),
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
    try:
        data = json.loads(content)
    except json.JSONDecodeError as error:
        raise FaceLivenessCheckError(
            "LLM liveness check returned invalid JSON."
        ) from error

    decision = str(data.get("decision", "uncertain")).lower()
    confidence = float(data.get("confidence", 0.0) or 0.0)
    reason = str(data.get("reason", "")).strip()
    is_live_face = bool(data.get("is_live_face")) and decision == "live"

    return FaceLivenessResult(
        is_live_face=is_live_face,
        decision=decision,
        confidence=confidence,
        reason=reason,
    )
