from typing import Iterable, Optional

def find_key(
    key: str, 
    items: Iterable[str],
    strip_chars: set[str] = {'_'},
    case_sensitive: bool = False,
) -> Optional[str]:
    search_items = list(items)
    for c in strip_chars:
        key = key.strip(c)
        search_items = [i.replace(c, '') for i in search_items]
    if not case_sensitive:
        key = key.lower()
        search_items = [i.lower() for i in search_items]
    search_dict = dict(zip(search_items, items))
    return search_dict.get(key, None)
