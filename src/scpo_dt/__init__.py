from scpo_dt._registry import register, lookup, available

__all__ = ["register", "lookup", "available", "load_config"]


def load_config(name: str) -> dict:
    import sys
    from pathlib import Path
    if sys.version_info >= (3, 11):
        import tomllib as _toml
    else:
        import tomli as _toml
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "conf" / f"{name}.toml"
        if candidate.is_file():
            with candidate.open("rb") as fh:
                return _toml.load(fh)
    raise FileNotFoundError(f"missing configuration: {name}.toml")
