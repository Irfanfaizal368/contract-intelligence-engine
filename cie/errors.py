class CIEError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class UnsupportedFileType(CIEError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLarge(CIEError):
    status_code = 413
    code = "file_too_large"


class DocumentParseError(CIEError):
    status_code = 422
    code = "parse_error"


class NoExtractableText(CIEError):
    status_code = 422
    code = "no_extractable_text"


class NotFound(CIEError):
    status_code = 404
    code = "not_found"


class LLMError(CIEError):
    status_code = 502
    code = "llm_error"


class RateLimited(CIEError):
    status_code = 429
    code = "rate_limited"
