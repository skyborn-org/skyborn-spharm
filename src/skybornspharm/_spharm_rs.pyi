from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str

def gaussian_lats_wts(
    nlat: int,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]: ...
def getlegfunc(lat_deg: float, ntrunc: int) -> npt.NDArray[np.float64]: ...
def ihgeod(m: int) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]: ...
def specintrp(
    rlon_rad: float,
    dataspec: npt.NDArray[np.complexfloating[Any, Any]],
    legfuncs: npt.NDArray[np.floating[Any]],
) -> float: ...
def lap(
    dataspec: npt.NDArray[np.complexfloating[Any, Any]],
    rsphere: float,
) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
def invlap(
    dataspec: npt.NDArray[np.complexfloating[Any, Any]],
    rsphere: float,
) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
def multsmoothfact(
    dataspec: npt.NDArray[np.complexfloating[Any, Any]],
    smooth: npt.NDArray[np.floating[Any]],
) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
def _enter_worker_scope() -> None: ...
def _exit_worker_scope() -> None: ...
def _default_rayon_threads() -> int: ...
def _active_rayon_threads() -> int: ...

class RustSpharmCore:
    def __init__(
        self,
        nlon: int,
        nlat: int,
        rsphere: float = 6371200.0,
        gridtype: str = "regular",
        legfunc: str = "stored",
        max_ntrunc: int | None = None,
    ) -> None: ...
    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]: ...
    @property
    def nlon(self) -> int: ...
    @property
    def nlat(self) -> int: ...
    @property
    def rsphere(self) -> float: ...
    @property
    def gridtype(self) -> str: ...
    @property
    def legfunc(self) -> str: ...
    @property
    def max_ntrunc(self) -> int: ...
    def _cached_table_bytes(self) -> int: ...
    def grdtospec(
        self,
        datagrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def spectogrd(
        self,
        dataspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> npt.NDArray[np.floating[Any]]: ...
    def getvrtdivspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> tuple[
        npt.NDArray[np.complexfloating[Any, Any]],
        npt.NDArray[np.complexfloating[Any, Any]],
    ]: ...
    def getvrtspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def getdivspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def getuv(
        self,
        vrtspec: npt.NDArray[np.complexfloating[Any, Any]],
        divspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getpsichi(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getpsi(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.floating[Any]]: ...
    def getchi(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.floating[Any]]: ...
    def getgrad(
        self,
        dataspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getgrad_pair(
        self,
        spec_a: npt.NDArray[np.complexfloating[Any, Any]],
        spec_b: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
    ]: ...

class RustReducedSpharmCore:
    def __init__(
        self,
        pl: npt.ArrayLike,
        rsphere: float = 6371200.0,
        legfunc: str = "stored",
    ) -> None: ...
    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]: ...
    @property
    def nlat(self) -> int: ...
    @property
    def npoints(self) -> int: ...
    @property
    def rsphere(self) -> float: ...
    @property
    def legfunc(self) -> str: ...
    def grdtospec(
        self,
        datagrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def spectogrd(
        self,
        dataspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> npt.NDArray[np.floating[Any]]: ...
    def spectogrd_pair(
        self,
        spec_a: npt.NDArray[np.complexfloating[Any, Any]],
        spec_b: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getvrtdivspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> tuple[
        npt.NDArray[np.complexfloating[Any, Any]],
        npt.NDArray[np.complexfloating[Any, Any]],
    ]: ...
    def getvrtspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def getdivspec(
        self,
        ugrid: npt.NDArray[np.floating[Any]],
        vgrid: npt.NDArray[np.floating[Any]],
        ntrunc: int | None = None,
        south_to_north: bool = False,
    ) -> npt.NDArray[np.complexfloating[Any, Any]]: ...
    def getuv(
        self,
        vrtspec: npt.NDArray[np.complexfloating[Any, Any]],
        divspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getgrad(
        self,
        dataspec: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.floating[Any]]]: ...
    def getgrad_pair(
        self,
        spec_a: npt.NDArray[np.complexfloating[Any, Any]],
        spec_b: npt.NDArray[np.complexfloating[Any, Any]],
        south_to_north: bool = False,
    ) -> tuple[
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
        npt.NDArray[np.floating[Any]],
    ]: ...
