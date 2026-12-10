import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.core.data import load_corpus  # noqa: E402
from app.core.sample_data import generate_records  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    return Settings(data_dir=tmp_path_factory.mktemp("nodata"), models_dir=tmp_path_factory.mktemp("models"),
                    log_level="WARNING", n_jobs=1)


@pytest.fixture(scope="session")
def corpus(settings):
    return load_corpus(settings)


@pytest.fixture(scope="session")
def records():
    return generate_records(per_category=8, seed=3)
