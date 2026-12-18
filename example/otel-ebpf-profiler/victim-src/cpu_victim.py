#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

def py_hot_leaf(n: int) -> int:
    total = 0
    for i in range(n):
        total += (i * 31) ^ (i >> 3)
    return total


def py_mid_compute(n: int) -> int:
    return py_hot_leaf(n) + 1


def py_outer_dispatch(n: int) -> int:
    return py_mid_compute(n) ^ 0x5A5A


def py_main() -> None:
    while True:
        py_outer_dispatch(400)


if __name__ == "__main__":
    py_main()
