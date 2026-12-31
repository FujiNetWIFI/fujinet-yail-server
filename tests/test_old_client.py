"""The original Atari client must get what it always got: see old_client_cases.py."""
from old_client_cases import PICTURES, answers


def test_the_original_client_gets_the_same_bytes(monkeypatch):
    want = (PICTURES / "answers.txt").read_text().splitlines()
    got = answers(lambda name, value: monkeypatch.setattr("yail.server." + name, value))
    assert len(got) == len(want) > 100
    assert [line for line in got if line not in want] == []
