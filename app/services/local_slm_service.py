"""
local_slm_service.py

retrieval 단계에서 추출한 top-k 후보를 바탕으로,
로컬 경량 SLM이 최종 canonical command를 선택하는 서비스.

추천 모델:
- Qwen/Qwen2.5-0.5B-Instruct
- Qwen/Qwen2.5-1.5B-Instruct

이 서비스는 generation을 자유롭게 하도록 두지 않고,
반드시 후보 명령 중 하나만 출력하도록 강하게 제한한다.
"""

from typing import List, Optional
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 환경에 맞춰 교체 가능
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
)

VALID_COMMANDS = {
    "move_forward",
    "move_backward",
    "turn_left",
    "turn_right",
    "take_photo",
}


def build_prompt(user_text: str, top_docs: List[dict]) -> str:
    """
    모델에게 줄 프롬프트를 구성한다.

    핵심 원칙:
    - 자유 설명 금지
    - 후보 중 하나만 출력
    - canonical command만 출력
    """
    candidate_lines = []
    for idx, doc in enumerate(top_docs, start=1):
        raw = doc["raw_doc"]
        examples = ", ".join(raw["examples"][:4])
        candidate_lines.append(
            f"{idx}. command={raw['command']}, description={raw['description']}, examples={examples}"
        )

    candidates_text = "\n".join(candidate_lines)

    return f"""
너는 로봇 제어 명령 분류기다.
사용자 입력을 아래 후보 명령 중 정확히 하나의 canonical command로 분류해야 한다.

규칙:
- 반드시 후보 command 중 하나만 출력한다.
- 설명하지 않는다.
- 다른 문장을 출력하지 않는다.
- 출력 형식은 command 이름 하나만 사용한다.

후보 명령:
{candidates_text}

사용자 입력:
{user_text}

출력:
""".strip()


def normalize_model_output(text: str) -> Optional[str]:
    """
    모델 출력을 정리하여 유효한 canonical command만 추출한다.
    """
    text = text.strip()

    # 첫 줄만 사용
    text = text.splitlines()[0].strip()

    # 코드블록/기호 제거
    text = re.sub(r"[`\"']", "", text).strip()

    # 혹시 문장 전체로 나와도 포함된 command가 있으면 추출
    for cmd in VALID_COMMANDS:
        if cmd == text:
            return cmd

    for cmd in VALID_COMMANDS:
        if cmd in text:
            return cmd

    return None


def select_command_with_slm(user_text: str, top_docs: List[dict]) -> Optional[str]:
    """
    retrieval top-k 결과를 바탕으로 로컬 SLM이 최종 command를 선택한다.
    """
    if not top_docs:
        return None

    prompt = build_prompt(user_text, top_docs)

    messages = [
        {"role": "system", "content": "너는 로봇 제어 명령을 canonical command로 분류하는 분류기다."},
        {"role": "user", "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.0,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return normalize_model_output(generated_text)
