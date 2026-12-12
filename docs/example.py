"""Select a supported stack version.

>>> versions = [(1, 2, 0), (1, 10, 1), (1, 9, 9)]
>>> select_latest_supported(versions, minimum=(1, 2, 0))
(1, 10, 1)
>>> select_latest_supported([(1, 9, 9), (1, 10, 1), (1, 2, 0)], minimum=(1, 2, 0))
(1, 10, 1)
>>> supports((1, 2, 0), minimum=(1, 2, 0))
True
>>> select_latest_supported([(1, 2, 0)], minimum=(1, 2, 0))
(1, 2, 0)
"""

Version = tuple[int, int, int]


def supports(version: Version, minimum: Version) -> bool:
    return version >= minimum


def select_latest_supported(versions: list[Version], minimum: Version) -> Version:
    supported = [version for version in versions if supports(version, minimum)]
    if not supported:
        raise ValueError(f"no version is at least {minimum}")
    return max(supported)


if __name__ == "__main__":
    sample = [(1, 2, 0), (1, 10, 1), (1, 9, 9)]
    print(select_latest_supported(sample, minimum=(1, 2, 0)))
