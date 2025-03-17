from typing import Self, Optional, Any
from pydantic import BaseModel, model_validator
from typing import TypeVar, Generic, Iterator, get_origin, get_args

from hoops_warlock.errors import APIError
from hoops_warlock.util.find import find_key


class APIData:
    @classmethod
    def get_cls_data(cls, data: dict, key: Optional[str] = None) -> list | dict:
        key = key or cls.__name__.lower()
        if (d := data.get(key, None)) is None:
            raise APIError(f'[{cls.__name__}] Invalid data. {data=} does not contain the key {key}.')
        return d
    

class ResourceData(APIData, BaseModel):
    @model_validator(mode='before')
    @classmethod
    def unwrap_if_needed(cls, data: Any) -> Any:
        print(f'{cls=} unwrapping data {data=}')
        if isinstance(data, dict) and len(data) == 1:
            if (k := find_key(cls.__name__, data.keys())) is not None:
                data = data[k]
                print(f'{cls=} unwrapped data {data=}')
        elif isinstance(data, list):
            kwargs = {}
            for d in data:
                print(f'inspecting key/value {d=}')
                if isinstance(d, list) and len(d) == 0:
                    continue
                if not isinstance(d, dict):
                    raise APIError(f'[{cls.__name__}] Invalid data. {d=} is not an instance of {dict}.')
                if not len(d) == 1:
                    raise APIError(f'[{cls.__name__}] Invalid data. {d=} does not contain exactly one item.')
                kwargs.update(d)
                # else:
                #     raise APIError(f'[{cls.__name__}] Invalid data {data=}. {d=} is not an instance of {dict} or does not contain exactly one item.')
            data = kwargs
            print(f'{cls=} unwrapped data {data=}')
        return data


class Resource(ResourceData):
    # @classmethod
    # def get_cls_data(cls, data: dict, key: Optional[str] = None) -> list:
    #     key = key or cls.__name__.lower()
    #     if not isinstance(d := super().get_cls_data(data=data, key=key), list):
    #         raise APIError(f'[{cls.__name__}] Invalid data. {d=} is not an instance of {list}.')
    #     return d
    
    @classmethod
    def from_data(cls, data: list[dict | list]) -> tuple[Self, list[dict | list] | None]:
        '''
        Return a tuple of the resource instance and the remaining data to be parsed.
        '''
        if isinstance(data, list):
            if not (data_len := len(data)) > 0:
                raise ValueError(f'[{cls.__name__}] Invalid data. {data=} is empty.')
            if not isinstance(kwargs := data[0], dict):
                if not isinstance(kwargs, list):
                    raise ValueError(f'[{cls.__name__}] Invalid data. {kwargs=} is not an instance of {dict}.')
            remaining_data = data[1:] if data_len > 1 else None
        elif isinstance(data, dict):
            kwargs = data
            remaining_data = None
        else:
            raise ValueError(f'[{cls.__name__}] Invalid data. {data=} is not an instance of {list} or {dict}.')
        
            # kwargs = {}
            # for i in data[0]:
            #     if isinstance(i, dict):
            #         kwargs.update(i)
        return cls.model_validate(kwargs), remaining_data
        # if data_len == 1:
        #     return o, None
        # return o, data[1:]


_R = TypeVar('_R', bound=Resource)


class Collection(APIData, Generic[_R]):
    RESOURCE_TYPE: type[_R]

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for b in getattr(cls, '__orig_bases__'):
            if issubclass(get_origin(b), Collection):
                r = get_args(b)[0]
                if isinstance(r, type):
                    if issubclass(r, Resource):
                        cls.RESOURCE_TYPE = r
                        break

    @classmethod
    def get_cls_data(cls, data: dict, key: Optional[str] = None) -> dict:
        key = key or cls.__name__.lower()
        if not isinstance(d := super().get_cls_data(data=data, key=key), dict):
            raise APIError(f'[{cls.__name__}] Invalid data. {d=} is not an instance of {dict}.')
        return d

    @classmethod
    def iter_resource(cls, data: dict) -> Iterator[tuple[_R, list[dict] | None]]:
        print(f'{cls=} raw data to iter for resources: {data=}')
        if not isinstance(data, dict):
            raise APIError(f'[{cls.__name__}] Invalid data. {data=} is not an instance of {dict}. Received {type(data)}')
        collection_data = data.copy()

        if (count := collection_data.pop('count', None)) is None:
            raise APIError(f'[{cls.__name__}] Invalid data. {collection_data=} does not contain a count.')
        if (c_len := len(collection_data)) != count:
            raise APIError(f'[{cls.__name__}] Invalid data. {collection_data=} contains {c_len} items. Expected {count}.')   
        
        for idx, c_item in collection_data.items():
            print(f'{cls=} {idx=}, {c_item=}')
            if len(c_item) != 1:
                raise APIError(f'[{cls.__name__}] Invalid data. Collection item {c_item=} does not contain exactly one item.')
            
            r_data = cls.RESOURCE_TYPE.get_cls_data(c_item)
            yield cls.RESOURCE_TYPE.from_data(data=r_data)