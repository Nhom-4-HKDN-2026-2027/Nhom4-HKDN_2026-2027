import pandas as pd
import pytest
from botocore.exceptions import ClientError

from retraining.policy_history_validation import COLUMNS
from scripts.build_rc2_persistence import POLICIES, R2_OBJECTS, load_rc2_inputs, with_persistence


def inputs():
    early, late = "2015-11-01T00:00:00Z", "2015-11-01T01:00:00Z"
    history = pd.DataFrame(
        [
            [t, p, 0, n, mae, mae, 1, 1, 1]
            for p in POLICIES
            for t, n, mae in [(early, 0, None), (late, 1, 2)]
        ],
        columns=COLUMNS,
    )
    predictions = pd.DataFrame(
        [
            dict(
                policy=p,
                label_delay_hours=0,
                prediction_id="station-hour",
                label_available_time=late,
                y_true=8,
                y_pred=6,
                y_pred_persistence=5,
            )
            for p in POLICIES
        ]
    )
    return history, predictions


def test_persistence_respects_release_and_cost():
    rows = with_persistence(*inputs()).query("policy == 'Persistence'")
    assert rows.mae.isna().tolist() == [True, False]
    assert rows.iloc[-1].mae == rows.iloc[-1].rmse == 3
    assert rows.retrain_cpu_seconds.sum() == 0


@pytest.mark.parametrize(
    "column,value",
    [("y_true", 9), ("prediction_id", "other"), ("y_pred_persistence", 4), ("y_pred", 7)],
)
def test_misaligned_data_rejected(column, value):
    h, p = inputs()
    p.loc[0, column] = value
    with pytest.raises(ValueError):
        with_persistence(h, p)


def test_rc2_recovery_rejects_missing_cloud_object_without_local_fallback(monkeypatch):
    import scripts.shared_data as shared

    class MissingObjectClient:
        def get_object(self, **kwargs):
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject")

    monkeypatch.setenv("SHARED_S3_BUCKET", "nhom4-data")
    monkeypatch.setattr(shared, "create_s3_client", MissingObjectClient)
    with pytest.raises(ClientError):
        load_rc2_inputs(90)


def test_rc2_recovery_rejects_checksum_mismatch(monkeypatch):
    import scripts.shared_data as shared

    class WrongBytesClient:
        def get_object(self, **kwargs):
            return {"Body": type("Body", (), {"read": lambda self: b"wrong object"})()}

    monkeypatch.setenv("SHARED_S3_BUCKET", "nhom4-data")
    monkeypatch.setattr(shared, "create_s3_client", WrongBytesClient)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_rc2_inputs(90)


def test_rc2_sources_are_pinned_for_both_windows():
    assert set(R2_OBJECTS) == {90, 365}
    assert all(set(objects) == {"history", "predictions"} for objects in R2_OBJECTS.values())
    for objects in R2_OBJECTS.values():
        assert all(len(record[2]) == 64 and record[1] > 0 for record in objects.values())
