"""Domain errors, mapped to HTTP status codes in the API layer."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


class NotFoundError(AppError):
    status_code = 404
    code = "not_found"


class ConflictError(AppError):
    status_code = 409
    code = "conflict"


class DatasetUnavailable(ConflictError):
    code = "dataset_unavailable"


class InvalidInput(AppError):
    status_code = 422
    code = "invalid_input"
