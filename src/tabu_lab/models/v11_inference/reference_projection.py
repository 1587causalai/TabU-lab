"""Project only the numeric Reference correction along the existing decoder axis."""

from dataclasses import replace

import torch


def project_coordinate(z0, z, visible_low, visible_high):
    # On a tie between a visible endpoint and z0, use the visible endpoint.
    lower = torch.where(z0 < visible_low, z0, visible_low)
    upper = torch.where(z0 > visible_high, z0, visible_high)
    # Equality at either endpoint uses the unchanged branch and its identity gradient.
    projected = torch.where(z < lower, lower, torch.where(z > upper, upper, z))
    return projected, lower, upper


class ReferenceProjection:
    """Install after the existing Reference gate. No Query labels are in the hook arguments."""

    def __init__(self, capture=False):
        self.capture = capture
        self.last = None

    def __call__(self, _module, args, prediction):
        _table, y_s, y_r, column = args
        if column.kind != "numeric":
            return None
        target = prediction.target
        if y_r is None:
            y_r = y_s
        s = target.coordinate(target.encode(y_s))
        r = target.coordinate(target.encode(y_r))
        visible_low = torch.minimum(s.min(), r.min())
        visible_high = torch.maximum(s.max(), r.max())
        z0 = target.coordinate(prediction.base)
        z = target.coordinate(prediction.code)
        z_next, lower, upper = project_coordinate(z0, z, visible_low, visible_high)
        active = (z < lower) | (z > upper)
        shift = (z_next - z).unsqueeze(-1) * target.direction
        replace_axis = active.unsqueeze(-1) & target.direction.ne(0)
        correction = torch.where(replace_axis, prediction.correction + shift, prediction.correction)
        if self.capture:
            self.last = {
                "active": active.detach(),
                "lower": lower.detach(),
                "upper": upper.detach(),
                "z_before": z.detach(),
                "z_requested": z_next.detach(),
            }
        return replace(prediction, correction=correction)
