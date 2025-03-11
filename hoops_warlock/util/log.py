import logging
import inspect

from hoops_warlock.config import LOG_LEVEL

logger = logging.getLogger('warlock')
logger.setLevel(LOG_LEVEL)


def configure_logging(
    fmt: str = '%(asctime)s :: %(levelname)s :: %(name)s :: %(module)s.%(funcName)s:%(lineno)d - %(message)s',
    level: int | str = LOG_LEVEL,
):
    if isinstance(level, str):
        level = logging.getLevelNamesMapping()[level.upper()]
    logging.basicConfig(format=fmt, level=level)