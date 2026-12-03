#!/usr/bin/env bash
# Run from an isolated copy of the upstream a5/src/st/smoke/testcase/tadd.
set -eo pipefail
source /usr/local/Ascend/cann-9.2.0/set_env.sh
export PTO_ISA_ROOT="$ASCEND_HOME_PATH/aarch64-linux"
export PATH="$PWD:$PATH"
export PYTHONPATH="$PWD/..:${REPORT_DEPS:?isolated plotly site directory}:$PYTHONPATH"
"$ASCEND_HOME_PATH/tools/ptoas/bin/ptoas" --pto-arch=a5 --enable-insert-sync --pto-backend=vpto --dump-vpto-ir tadd.pto -o kernel.o
bisheng -xcce -fPIC -O2 --cce-aicore-arch=dav-c310-vec -std=c++17 -c launch.cpp -o launch.o
bisheng --cce-fatobj-link -shared launch.o kernel.o -o libtadd_kernel.so
g++ -std=c++17 -O2 -I../../../common -I"$ASCEND_HOME_PATH/include" main.cpp -L. -ltadd_kernel -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -Wl,-rpath,'$ORIGIN' -o tadd
python3 gen_data.py
npusim record -s Ascend950 -n 0 -g -o "$PWD/simulation" -u f32_16x64 ./tadd
cmp f32_16x64/output.bin f32_16x64/golden.bin
sha256sum tadd.pto kernel.o libtadd_kernel.so tadd

