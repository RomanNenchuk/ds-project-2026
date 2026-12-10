from __future__ import annotations

import threading
from dataclasses import dataclass, field

from fastapi import Request

from ..config import Settings
from ..core.service import DatasetService
from ..core.store import ModelStore


@dataclass
class AppState:
    settings: Settings
    dataset: DatasetService
    store: ModelStore
    train_lock: threading.Lock = field(default_factory=threading.Lock)


def get_state(request: Request) -> AppState:
    return request.app.state.app_state
