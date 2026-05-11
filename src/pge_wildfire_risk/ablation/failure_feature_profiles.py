"""Named failure feature subsets used in the paper ablation study."""

from __future__ import annotations

from dataclasses import dataclass


SNAPSHOT_ALL_FEATURE_NAMES = [
    "wx_hourly_u10",
    "wx_hourly_v10",
    "wx_hourly_ws",
    "wx_hourly_gust",
    "wx_hourly_wdir_sin",
    "wx_hourly_wdir_cos",
]

TEMPORAL_ALL_FEATURE_NAMES = [
    "wx_intraday_mean_u10",
    "wx_intraday_mean_v10",
    "wx_intraday_mean_ws",
    "wx_intraday_max_gust",
    "wx_intraday_wdir_sin",
    "wx_intraday_wdir_cos",
]


@dataclass(frozen=True)
class FeatureProfile:
    name: str
    indices: tuple[int, ...]
    description: str


FEATURE_PROFILES: dict[str, FeatureProfile] = {
    "all": FeatureProfile(
        name="all",
        indices=(0, 1, 2, 3, 4, 5),
        description="Keep the full hourly augmentation block.",
    ),
    "speed_gust": FeatureProfile(
        name="speed_gust",
        indices=(2, 3),
        description="Keep only wind-speed magnitude and gust strength.",
    ),
    "vector_gust": FeatureProfile(
        name="vector_gust",
        indices=(0, 1, 3),
        description="Keep u/v vector components plus gust, drop redundant speed and direction summary.",
    ),
}


def profile_names_csv() -> str:
    return ",".join(FEATURE_PROFILES.keys())


def get_profile(profile_name: str) -> FeatureProfile:
    normalized = str(profile_name).strip().lower()
    if normalized not in FEATURE_PROFILES:
        raise KeyError(f"Unknown feature profile: {profile_name}")
    return FEATURE_PROFILES[normalized]


def feature_names_for_profile(profile_name: str, *, temporal: bool) -> list[str]:
    profile = get_profile(profile_name)
    source = TEMPORAL_ALL_FEATURE_NAMES if temporal else SNAPSHOT_ALL_FEATURE_NAMES
    return [source[idx] for idx in profile.indices]


def select_profile_columns(matrix, profile_name: str):
    profile = get_profile(profile_name)
    return matrix[:, list(profile.indices)]


__all__ = [
    "FEATURE_PROFILES",
    "FeatureProfile",
    "SNAPSHOT_ALL_FEATURE_NAMES",
    "TEMPORAL_ALL_FEATURE_NAMES",
    "feature_names_for_profile",
    "get_profile",
    "profile_names_csv",
    "select_profile_columns",
]
