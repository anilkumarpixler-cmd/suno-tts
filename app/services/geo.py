"""City / region / country of an IP, from the free MaxMind GeoLite2-City file on this server
(GEOIP_DB_PATH). Nothing is sent to another service. Without the file, or for a local IP
(127.0.0.1, 192.168.x.x while testing), the location is None."""

import ipaddress

from app import config

_reader = None
_tried = False


def _get_reader():
    global _reader, _tried
    if _tried:
        return _reader
    _tried = True
    try:
        import geoip2.database

        _reader = geoip2.database.Reader(config.GEOIP_DB_PATH)
        print(f"[geo] using {config.GEOIP_DB_PATH}", flush=True)
    except Exception as error:
        # Not installed / no file: logins are saved without a location.
        print(f"[geo] no IP location ({error})", flush=True)
        _reader = None
    return _reader


def ip_to_location(ip: str | None) -> str | None:
    """e.g. "Mohali, Punjab, India"; None when it is not known."""
    if not ip:
        return None
    try:
        if not ipaddress.ip_address(ip).is_global:
            return None
    except ValueError:
        return None
    reader = _get_reader()
    if reader is None:
        return None
    try:
        found = reader.city(ip)
    except Exception:
        # Not in the file (geoip2 AddressNotFoundError) or a bad address.
        return None
    parts: list[str] = []
    for name in (found.city.name, found.subdivisions.most_specific.name, found.country.name):
        if name and name not in parts:
            parts.append(name)
    return ", ".join(parts)[:120] or None
