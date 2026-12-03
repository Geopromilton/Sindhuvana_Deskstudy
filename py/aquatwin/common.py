"""Browser shim for aquatwin.common: the storm and drought planners only need now().
The desktop common.py also handles site folders, YAML manifests and matplotlib, which the website does not use."""
import datetime as dt


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M")
