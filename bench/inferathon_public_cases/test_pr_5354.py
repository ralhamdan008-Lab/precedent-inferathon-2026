from urllib3.util.retry import Retry


def test_oversized_retry_after_is_clamped_instead_of_leaking_int_value_error():
    retry = Retry()
    value = "1" * 4301
    try:
        actual = retry.parse_retry_after(value)
    except ValueError as exc:
        # Normalize the historical CPython conversion failure into a stable,
        # assertion-style reproducer for the base/head comparison.
        assert "Exceeds the limit" in str(exc)
        actual = None

    assert actual == retry.retry_after_max
