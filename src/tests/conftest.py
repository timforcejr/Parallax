"""Auto-assigns the `fast` marker declared in pytest.ini.

Every collected test in src/tests gets `fast` unless it is already marked
`slow` or its module basename is in SLOW_MODULES below (reserve this list for
whole files of heavy full-corpus/alignment tests, not individual cases --
mark those `@pytest.mark.slow` instead). Without this hook `pytest -q -m fast
src/tests`
selects nothing and exits 5 ("N deselected"), which is indistinguishable from
an unrunnable suite.
"""

SLOW_MODULES: set[str] = set()


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("slow") is not None:
            continue
        module_name = item.nodeid.split("::", 1)[0].rsplit("/", 1)[-1]
        if module_name in SLOW_MODULES:
            continue
        item.add_marker("fast")
