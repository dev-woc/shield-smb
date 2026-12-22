import shield_smb


def test_import_and_version():
    assert isinstance(shield_smb.__version__, str)
    assert shield_smb.__version__


def test_trivial():
    assert 1 + 1 == 2
