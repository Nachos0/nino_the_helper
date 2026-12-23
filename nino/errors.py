"""Error types with user-facing messages."""


class NinoError(Exception):
    """Base class for expected, user-facing failures."""


class ModelNotFoundError(NinoError):
    """No usable text GGUF model was found."""


class RuntimeNotFoundError(NinoError):
    """No llama.cpp server binary was found."""


class ModelResponseError(NinoError):
    """The local model returned something Nino could not use."""
