import json, redis
from .settings import REDIS_URL, TS_TTL, EG_TTL

r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

def ttl_for_class(clazz: str) -> int:
    return TS_TTL if clazz == "time_sensitive" else EG_TTL

def exact_get(key: str):
    return r.get(key)

def exact_set(key: str, obj: dict, clazz: str):
    r.setex(key, ttl_for_class(clazz), json.dumps(obj))