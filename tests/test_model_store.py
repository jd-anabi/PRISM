"""The store of models of one's own (core/Helpers/model_store.py): the names a model may be saved under.

WHAT THIS LOCKS DOWN
    * A model of one's own may be named as a model an earlier PRISM shipped was named, or with such a name inside its
      own: no name is reserved for a model PRISM ships, since PRISM ships none but models of one's own. A record an
      earlier PRISM made is told by the marks it carries, never by its model's name, so a model so named is no
      record's. The name is still checked as every name is: a letter first, letters, digits and underscores after it,
      24 characters at most, and no name Windows reserves for a device.
"""
import pytest

from core.Helpers import model_store


def test_a_model_may_be_named_like_an_old_built_in():
    """The names of the models an earlier PRISM shipped, and names that hold one, are accepted as any other, each in
    capitals; a name Windows reserves for a device, and one that is no name, are still refused."""
    for name, canonical in (("Nadrowski", "NADROWSKI"), ("hopf", "HOPF"), ("BP", "BP"),
                            ("my_nadrowski_2", "MY_NADROWSKI_2")):
        assert model_store.validate_name(name) == canonical, name
    for name, said in (("NUL", "reserved Windows device name"), ("2fast", "must start with a letter"),
                       ("x" * 25, "max 24 chars")):
        with pytest.raises(ValueError, match=said):
            model_store.validate_name(name)
