#!/bin/sh
# Linux / macOS: run this file (./run_demo.sh). It compiles and runs the demonstration.
cd "$(dirname "$0")" || exit 1
g++ -std=c++14 -O2 -Iinclude -DDATA_DIR='"examples/data"' examples/demo.cpp src/dataset.cpp src/gnb_training.cpp \
    src/gnb_inference.cpp src/gnb_save.cpp src/gnb_load.cpp src/metrics.cpp -o demo || exit 1
./demo
