"""Public fixed installation region for tower construction, in metres."""
BUILD_ZONE = {
    "version": "front-central-tower-zone-v2",
    "xy_bounds_m": [[-.15, -.35], [.15, -.05]],
    "center_xy_m": [0., -.20],
    "size_m": [.30, .30],
    "rule": "The entire horizontal projection of the connected structure must lie within the zone, including its boundary. A structure that crosses the boundary during the final second earns no credit.",
}
