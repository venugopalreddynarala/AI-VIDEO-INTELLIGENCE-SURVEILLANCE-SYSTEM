"""Storage module - Database and file persistence."""

# Lazy imports to avoid triggering heavy dependencies at import time
def __getattr__(name):
    if name in ("DatabaseManager", "get_db_manager"):
        from survivalence.storage.database import DatabaseManager, get_db_manager
        return {"DatabaseManager": DatabaseManager, "get_db_manager": get_db_manager}[name]
    if name in ("Base", "AlertRecord", "CameraRecord", "EventRecord"):
        from survivalence.storage import schemas
        return getattr(schemas, name)
    if name == "RedisCache":
        from survivalence.storage.cache import RedisCache
        return RedisCache
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
