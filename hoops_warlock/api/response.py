from httpx import Response

from hoops_warlock.errors import APIError
from hoops_warlock.util.log import logger


YAHOO_CONTENT_KEY = 'fantasy_content'
YAHOO_ERROR_KEY = 'error'
YAHOO_ERROR_DESC_KEY = 'description'


def handle_response(resp: Response) -> dict:
    data = resp.json()
    logger.debug(f'{data=}')
    if not isinstance(data, dict):
        raise APIError(f'Invalid response. {data=} is not an instance of {dict}.')
    if (err := data.get(YAHOO_ERROR_KEY, None)) is not None:
        if isinstance(err, dict):
            if (err_desc := err.get(YAHOO_ERROR_DESC_KEY, None)) is not None:
                raise APIError(err_desc)
        raise APIError(f'Unknown error: {err}')
    if (data := data.get(YAHOO_CONTENT_KEY)) is None:
        raise ValueError(f'Invalid response. {data=} does not contain the key {YAHOO_CONTENT_KEY}')
    if not isinstance(data, dict):
        raise ValueError(f'Invalid response. {data=} is not an instance of {dict}.')
    return data