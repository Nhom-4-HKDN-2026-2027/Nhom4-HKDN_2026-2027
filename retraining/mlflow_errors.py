"""Helpers for classifying MLflow Registry errors cleanly."""

from mlflow.exceptions import MlflowException


def is_mlflow_not_found_error(exc: BaseException) -> bool:
    """Return True only when MLflow explicitly reports a missing model or alias."""
    if not isinstance(exc, MlflowException):
        return False

    error_code = str(getattr(exc, "error_code", "") or "")
    if error_code == "RESOURCE_DOES_NOT_EXIST":
        return True

    get_status = getattr(exc, "get_http_status_code", None)
    if callable(get_status) and get_status() == 404:
        return True

    # MLflow 3.x raises INVALID_PARAMETER_VALUE ("Registered model alias ... not found.")
    # when a registered model exists without the requested alias.
    if error_code == "INVALID_PARAMETER_VALUE":
        msg = str(exc).lower()
        return "not found" in msg and ("alias" in msg or "registered model" in msg)

    return False
