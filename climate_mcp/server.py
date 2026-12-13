"""FastMCP server: tools over point climate data. Run with `python -m climate_mcp.server`."""

from __future__ import annotations

import functools
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

from . import indices
from .data import SOURCES, VARIABLES, DataLayer, InputError, check

# The allowed values and formats go into the tool schema, so a model sees them before its first call.
# They are hints only: `check` still validates every request and explains what is wrong.
_IDS = {"enum": sorted(SOURCES)}
Source = Annotated[str, Field(description="Source id: nasa_power (NASA POWER; rainfall and temperature) or chirps (CHIRPS; rainfall only)",
                              json_schema_extra=_IDS)]
Sources = Annotated[list[str], Field(description="Two source ids, for example ['chirps', 'nasa_power']", json_schema_extra={"items": {"type": "string", **_IDS}})]
Variable = Annotated[str, Field(description="Variable to compare", json_schema_extra={"enum": sorted(VARIABLES)})]
Lat = Annotated[float, Field(description="Latitude in decimal degrees, south negative")]
Lon = Annotated[float, Field(description="Longitude in decimal degrees, west negative")]
Start = Annotated[str, Field(description="First day, YYYY-MM-DD")]
End = Annotated[str, Field(description="Last day (included), YYYY-MM-DD; at most 3 years after start")]


def build(layer: DataLayer | None = None) -> FastMCP:
    layer = layer or DataLayer()
    mcp = FastMCP("climate-data")

    def guarded(fn):
        @functools.wraps(fn)   # keeps the signature, which FastMCP reads to build the tool schema
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except InputError as e:
                raise ToolError(f"invalid request: {e}") from None
            except (TimeoutError, RuntimeError) as e:
                raise ToolError(str(e)) from None
        return wrapper

    @mcp.tool
    def list_sources() -> dict:
        """Climate data sources this server offers: variables, first date, resolution, credentials, licence."""
        return SOURCES

    @mcp.tool
    @guarded
    def rainfall_summary(source: Source, lat: Lat, lon: Lon, start: Start, end: End) -> dict:
        """Rainfall at a point between two dates (inclusive, YYYY-MM-DD): total mm, wet days (>= 1 mm),
        wettest day, and the longest dry spell (consecutive days below 1 mm). Up to 3 years per call."""
        d0, d1 = check(source, lat, lon, start, end, "precipitation")
        return {"source": source, "lat": lat, "lon": lon, "start": start, "end": end,
                **indices.rainfall_summary(layer.series(source, lat, lon, d0, d1, "precipitation"))}

    @mcp.tool
    @guarded
    def monthly_rainfall(source: Source, lat: Lat, lon: Lon, start: Start, end: End) -> dict:
        """Monthly rainfall totals (mm) at a point between two dates (YYYY-MM-DD)."""
        d0, d1 = check(source, lat, lon, start, end, "precipitation")
        return {"source": source, "monthly_mm": indices.monthly_totals(layer.series(source, lat, lon, d0, d1, "precipitation"))}

    @mcp.tool
    @guarded
    def heat_summary(source: Source, lat: Lat, lon: Lon, start: Start, end: End, threshold_c: float = 35.0) -> dict:
        """Days with daily maximum temperature above threshold_c (default 35) at a point, the longest run
        of such days, mean daily maximum and the hottest day. Dates YYYY-MM-DD, up to 3 years."""
        if not -10 <= threshold_c <= 60:
            raise InputError("threshold_c must be between -10 and 60")
        d0, d1 = check(source, lat, lon, start, end, "max_temperature")
        return {"source": source, **indices.heat_summary(layer.series(source, lat, lon, d0, d1, "max_temperature"), threshold_c)}

    @mcp.tool
    @guarded
    def compare_sources(variable: Variable, lat: Lat, lon: Lon, start: Start, end: End, sources: Sources) -> dict:
        """Compare 2-3 sources for one variable at a point: per-source mean, total and missing days,
        and the correlation of their daily values."""
        if not 2 <= len(sources) <= 3:
            raise InputError("give two or three sources")
        series = {}
        for s in sources:
            d0, d1 = check(s, lat, lon, start, end, variable)
            series[s] = layer.series(s, lat, lon, d0, d1, variable)
        return {"variable": variable, **indices.compare(series)}

    return mcp


if __name__ == "__main__":
    build().run()
