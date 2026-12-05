import json


def to_json_text(data) -> str | None:
    if data is None:
        return None
    return json.dumps(data, ensure_ascii=False)