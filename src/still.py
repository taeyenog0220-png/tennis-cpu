"""The two players, made once and cached."""
import os
import subprocess
import sys
from body import avatar
from player import Player


def spec(i):
    return Player(1, .945, True, half_sh=.172, half_hp=.098) if i else Player(-1, 1.0, False, half_sh=.190, legs=.022)


def make_players():
    other = subprocess.Popen([sys.executable, os.path.abspath(__file__), '1'])          # sculpt both at the same time
    a = avatar(spec(0), False)
    other.wait()
    return [a, avatar(spec(1), True)]


if __name__ == '__main__':
    avatar(spec(1), True)
