from __future__ import annotations

import importlib


REQUIRED = [
    "numpy",
    "PIL",
    "requests",
    "fastapi",
    "uvicorn",
    "pydantic",
]


OPTIONAL = [
    "scipy",
    "trimesh",
    "shapely",
    "openai",
    "transformers",
    "torch",
    "vllm",
    "deepspeed",
    "flash_attn",
    "sentence_transformers",
    "open_clip",
]


def check_modules(names: list[str]) -> tuple[list[str], list[str]]:
    present: list[str] = []
    missing: list[str] = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
        else:
            present.append(name)
    return present, missing


def main() -> int:
    required_ok, required_missing = check_modules(REQUIRED)
    optional_ok, optional_missing = check_modules(OPTIONAL)

    print("MUSE environment check")
    print(f"required ok: {', '.join(required_ok) if required_ok else 'none'}")
    print(
        f"required missing: {', '.join(required_missing) if required_missing else 'none'}"
    )
    print(f"optional ok: {', '.join(optional_ok) if optional_ok else 'none'}")
    print(
        f"optional missing: {', '.join(optional_missing) if optional_missing else 'none'}"
    )

    return 1 if required_missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

