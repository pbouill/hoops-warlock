import logging

from hoops_warlock.config import LOG_LEVEL

logger = logging.getLogger('warlock')
logger.setLevel(LOG_LEVEL)