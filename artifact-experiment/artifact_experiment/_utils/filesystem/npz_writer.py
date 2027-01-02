from collections.abc import Mapping
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from numpy.typing import NDArray


class NpzWriter:
    @staticmethod
    def write(path: str, arrays: Mapping[str, NDArray[np.generic]]) -> None:
        # np.savez takes the names as its own keyword arguments, so "file" is refused there.
        with ZipFile(file=path, mode="w", compression=ZIP_DEFLATED) as archive:
            for name, array in arrays.items():
                with archive.open(name=f"{name}.npy", mode="w", force_zip64=True) as member:
                    np.lib.format.write_array(
                        fp=member, array=np.asanyarray(a=array), allow_pickle=True
                    )
