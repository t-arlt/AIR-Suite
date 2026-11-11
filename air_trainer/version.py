"""Compatibility aliases for the canonical AIR Suite project identity."""

from air_core.version import (
    AUTHOR_NAME,
    INSTITUTE_NAME,
    SUITE_VERSION,
    TRAINER_NAME,
)

APP_NAME = TRAINER_NAME
APP_VERSION = SUITE_VERSION
APP_TITLE = f"{APP_NAME} v{APP_VERSION}"
APP_LEGACY_RELEASE = ""
# Retained for third-party integrations using the original interface.
APP_CREDIT = AUTHOR_NAME
AUTHOR = AUTHOR_NAME
ORGANIZATION = INSTITUTE_NAME
