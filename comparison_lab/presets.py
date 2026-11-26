"""Named groups of models, so a whole combination can be run with --preset."""
PRESETS = {
    "core": ["previous", "marcel", "ridge", "forest"],
    "hybrids": ["ridge_history", "marcel_residual_ridge", "blend:ridge+marcel", "blend:ridge+forest"],
    "boosting": ["hgb", "hgb_history", "marcel_residual_hgb"],
}
PRESETS["all"] = [m for key in ("core", "hybrids", "boosting") for m in PRESETS[key]]
