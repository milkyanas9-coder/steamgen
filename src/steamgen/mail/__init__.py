"""DuckDuckGo Email Protection helpers."""

from steamgen.mail.duck import (  # noqa: F401
    DOMAIN,
    TOKEN_ENV,
    TOKEN_FILE_ENV,
    DuckAliasError,
    create_alias,
    record_alias,
    token_from_env,
    update_alias,
)

__all__ = [
    "DOMAIN",
    "TOKEN_ENV",
    "TOKEN_FILE_ENV",
    "DuckAliasError",
    "create_alias",
    "record_alias",
    "token_from_env",
    "update_alias",
]
