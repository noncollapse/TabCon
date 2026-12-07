"""TabCon public interface (the backbone is imported only when needed)."""

__version__ = "0.2.0"


def __getattr__(name):
    if name == "TabConRegressor":
        from .api import TabConRegressor

        return TabConRegressor
    raise AttributeError(name)


__all__ = ["TabConRegressor"]
