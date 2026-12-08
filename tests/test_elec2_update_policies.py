from datetime import timedelta

import pytest

from models.update_policies import elec2
from models.update_policies.adapters import to_training_example

CSV = (
    b"ma_mau,date,day,period,nswprice,nswdemand,"
    b"vicprice,vicdemand,transfer,class\n"
    b"1,0,2,0,0.1,0.2,0.3,0.4,0.5,UP\n"
    b"2,0,2,0.1,0.2,0.3,0.4,0.5,0.6,DOWN\n"
    b"3,0,2,0.2,0.3,0.4,0.5,0.6,0.7,UP\n"
)


def test_source_order_and_previous_label():
    df = elec2.parse_elec2(CSV, expected_rows=3)
    samples = elec2.to_stream(df)

    assert [s.sample_id for s in samples] == ["1", "2", "3"]
    assert [s.actual for s in samples] == [1.0, 0.0, 1.0]
    assert [s.baseline for s in samples] == [None, 1.0, 0.0]

    assert samples[1].forecast_at - samples[0].forecast_at == (timedelta(minutes=30))

    for sample in samples:
        assert sample.forecast_at == sample.label_available_at
        assert len(sample.features) == 8


def test_invalid_ids_rejected():
    corrupted = CSV.replace(b"\n2,0,", b"\n1,0,")

    with pytest.raises(ValueError):
        elec2.parse_elec2(corrupted, expected_rows=3)


def test_invalid_label_rejected():
    corrupted = CSV.replace(b"DOWN", b"UNKNOWN")

    with pytest.raises(ValueError):
        elec2.parse_elec2(corrupted, expected_rows=3)


def test_nonfinite_feature_rejected():
    corrupted = CSV.replace(b"0.5,UP", b"inf,UP")

    with pytest.raises(ValueError):
        elec2.parse_elec2(corrupted, expected_rows=3)


def test_wrong_row_count_rejected():
    with pytest.raises(ValueError):
        elec2.parse_elec2(CSV)


def test_official_minio_interface(monkeypatch):
    calls = []

    def fake_read(key):
        calls.append(key)
        return CSV

    original_parse = elec2.parse_elec2

    monkeypatch.setattr(elec2, "read_input", fake_read)
    monkeypatch.setattr(
        elec2,
        "parse_elec2",
        lambda content: original_parse(content, expected_rows=3),
    )

    assert len(elec2.load_elec2()) == 3
    assert calls == [elec2.OBJECT_KEY]


def test_independent_trainers_and_prediction_integrity():
    samples = elec2.to_stream(elec2.parse_elec2(CSV, expected_rows=3))

    examples = tuple(to_training_example(sample, samples[-1].forecast_at) for sample in samples[:2])

    adapter = elec2.Elec2Trainer(0.05)
    model_a = adapter.fit(examples)
    model_b = adapter.fit(examples)

    assert model_a is not model_b

    fingerprint = adapter.fingerprint(model_a)

    predicted = adapter.predict(
        model_a,
        (samples[-1].features,),
    )

    assert predicted[0] in (0.0, 1.0)
    assert adapter.fingerprint(model_a) == fingerprint

    model_b.learn_one(
        dict(zip(elec2.FEATURES, samples[-1].features, strict=True)),
        True,
    )

    assert adapter.fingerprint(model_a) == fingerprint


@pytest.mark.parametrize("delay, lag", [(0, 1), (24, 48), (72, 144)])
def test_delayed_baseline_and_bounded_replay(delay, lag):
    from dataclasses import replace

    from models.update_policies.policies import NoUpdatePolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    seed = elec2.to_stream(elec2.parse_elec2(CSV, expected_rows=3))
    source = tuple(
        replace(
            seed[i % 3],
            sample_id=str(i),
            forecast_at=elec2.CLOCK_START + i * elec2.CLOCK_INTERVAL,
            label_available_at=elec2.CLOCK_START + i * elec2.CLOCK_INTERVAL,
            baseline=seed[(i - 1) % 3].actual if i else None,
        )
        for i in range(500)
    )
    samples = elec2.with_label_delay(source, delay)
    assert samples[lag - 1].baseline is None
    assert samples[lag].baseline == source[0].actual
    if delay == 0:
        assert samples == source
    first = samples[250].forecast_at
    end = samples[-1].forecast_at + elec2.CLOCK_INTERVAL
    history = tuple(s for s in samples[:250] if s.label_available_at <= first)
    pending = tuple(s for s in samples[:250] if s.label_available_at > first)
    result = run_replay(
        elec2.Elec2Trainer(0.01),
        NoUpdatePolicy(),
        history,
        samples[250:],
        ReplayConfig(
            min_training_samples=2, min_validation_samples=2, elec2_label_delay_hours=delay
        ),
        pending_history=pending,
        replay_end_exclusive=end,
    )
    assert len(result.predictions) == 250 - delay * 2
    assert result.retrain_count == 0
    assert all(p.label_available_at < end for p in result.predictions)
    assert all(
        p.baseline_prediction == samples[int(p.sample_id)].baseline for p in result.predictions
    )
    broken = replace(samples[250], baseline=1.0 - samples[250].baseline)
    with pytest.raises(ValueError, match="baseline mismatch"):
        run_replay(
            elec2.Elec2Trainer(0.01),
            NoUpdatePolicy(),
            history,
            (broken, *samples[251:]),
            ReplayConfig(
                min_training_samples=2, min_validation_samples=2, elec2_label_delay_hours=delay
            ),
            pending_history=pending,
            replay_end_exclusive=end,
        )


def test_delayed_classification_metrics():
    from models.update_policies.elec2_experiment import classification_metrics

    result = classification_metrics((1, 1, 0, 0), (1, 0, 1, 0))
    assert result["accuracy"] == result["precision"] == result["recall"] == result["f1"] == 0.5
