#!/bin/bash

cd build/ || exit
make

./ann-ip "$@" "$@"
