"""Validate media provenance and viewing boundaries, never infer visible content."""

from .domain import VerificationResult
from .evidence import served


def check_observation(o, claim, *, silent=False, authorized_crop=None):
    errors = []
    reviews = ["semantic and creative review required"]
    if (claim.delivery_id, claim.ad_id) != (o.key, o.ad.ad_id):
        errors.append("variant identity")
    if claim.source not in (*o.ad.assets, o.ad.ad_id):
        errors.append("unknown asset")
    if (
        len(o.ad.assets) > 1
        and claim.source != o.ad.ad_id
        and claim.gallery_position is None
    ):
        errors.append("missing position")
    if claim.gallery_position:
        pos = claim.gallery_position - 1
        if pos >= len(o.ad.assets) or claim.source != o.ad.assets[pos]:
            errors.append("gallery mismatch")
    if claim.interval:
        window = served(o)
        start, end = claim.interval
        if not window or not window[0] <= start < end <= window[1]:
            errors.append("outside served window")
    if claim.crop:
        x, y, r, b = claim.crop
        if not (0 <= x < r <= 1 and 0 <= y < b <= 1 and claim.crop == authorized_crop):
            errors.append("unapproved crop")
    if silent and claim.audio_verified:
        errors.append("audio evidence in muted placement")
    return VerificationResult(
        status="FAIL" if errors else "REVIEW",
        failures=tuple(errors),
        reviews=tuple(reviews),
    )
