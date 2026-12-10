"""Unit tests of ModelService (no HTTP)."""
import pytest

from api.model_service import ModelNotReadyError, ModelService, ValidationFailed
from api.schemas import TrainRequest


@pytest.fixture()
def svc(tmp_path):
    s = ModelService(tmp_path / "d.csv", tmp_path / "m.joblib")
    s.generate_dataset(400, 3)
    return s


def test_requires_model(svc):
    with pytest.raises(ModelNotReadyError):
        svc.predict_one({"city": "Austin"})


def test_train_is_reproducible(svc):
    req = TrainRequest(params={"n_estimators": 15})
    a = svc.train(req)["metrics"]
    b = svc.train(req)["metrics"]
    assert a == b


def test_locked_params_rejected(svc):
    with pytest.raises(ValidationFailed):
        svc.train(TrainRequest(params={"n_jobs": 1}))


def test_preprocessing_persisted_in_artifact(svc):
    svc.train(TrainRequest(params={"n_estimators": 10}))
    fresh = ModelService(svc.data_path, svc.model_path)
    assert fresh.load_model_from_disk()
    assert set(fresh._artifact.pipeline.named_steps) == {"preprocessor", "model"}
    assert fresh.predict_one({"city": "Austin"}) == svc.predict_one({"city": "Austin"})
