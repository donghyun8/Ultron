ALLOWED_ROLES = {"superuser", "user", "viewer"}


def validate_role(role: str) -> bool:
    """
role_service.py

시스템에서 허용하는 사용자 role을 정의하고 검증하는 모듈.

현재 허용 role:
- superuser: 이동 + 사진 촬영 포함 모든 명령 가능
- user: 이동 관련 명령만 가능
- viewer: 제어 명령 불가
"""
    return role in ALLOWED_ROLES
