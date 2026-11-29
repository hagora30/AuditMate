import auditmate


def test_package_imports_and_has_version():
    assert auditmate.__version__ == "0.1.0"
