from hypothesis import Phase, settings

# For scripts/break_it.py, which only asks whether a test fails, not what the smallest failing case is.
settings.register_profile("no-shrink", phases=[Phase.explicit, Phase.generate], deadline=None, database=None)
