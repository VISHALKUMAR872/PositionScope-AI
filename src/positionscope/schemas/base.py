"""Pydantic v1/v2 compatibility base model."""

from __future__ import annotations

import json
from typing import Any, Dict, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound="CompatModel")


class CompatModel(BaseModel):
    """BaseModel providing unified dump/load helpers across Pydantic 1.x and 2.x."""

    def to_dict(self) -> Dict[str, Any]:
        if hasattr(self, "model_dump"):
            return self.model_dump(mode="json")  # type: ignore[attr-defined]
        return json.loads(self.json())

    def to_json(self) -> str:
        if hasattr(self, "model_dump_json"):
            return self.model_dump_json()  # type: ignore[attr-defined]
        return self.json()

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
        if hasattr(cls, "model_validate"):
            return cls.model_validate(data)  # type: ignore[attr-defined]
        return cls.parse_obj(data)

    @classmethod
    def from_json(cls: Type[T], raw: str) -> T:
        if hasattr(cls, "model_validate_json"):
            return cls.model_validate_json(raw)  # type: ignore[attr-defined]
        return cls.parse_raw(raw)
