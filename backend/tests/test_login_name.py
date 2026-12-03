"""Sin usuario en /etc/passwd, getpass.getuser() reventaba en los workers (03/12)."""

import getpass

from ocabra.bootstrap import ensure_login_name


def test_sin_logname_ni_user_queda_un_nombre(monkeypatch):
    for key in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.delenv(key, raising=False)
    ensure_login_name()
    assert getpass.getuser() == "ocabra"


def test_respeta_el_que_hubiera(monkeypatch):
    monkeypatch.setenv("USER", "javi")
    monkeypatch.delenv("LOGNAME", raising=False)
    ensure_login_name()
    assert getpass.getuser() == "javi"
