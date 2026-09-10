"""Placeholder for a future Janelia MaleCNS connectome loader."""


class ConnectomeLoader:
    """Future loader API; intentionally unavailable in milestone one."""

    @staticmethod
    def load(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise NotImplementedError("Connectome loading is a future milestone.")

