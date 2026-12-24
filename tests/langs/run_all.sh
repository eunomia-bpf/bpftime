#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
src=tests/langs
out="$PWD/target/langs"
mkdir -p "$out"
if [[ ${1:-} == aarch64 ]]; then
    dir="$PWD/target/aarch64-unknown-linux-gnu/release"
    cargo build --locked --release -p inline-hook --target aarch64-unknown-linux-gnu
    aarch64-linux-gnu-g++ -O2 -Iinclude "$src/cpp_unwind.cpp" -L"$dir" -linline_hook \
        -Wl,-rpath,"$dir" -o "$out/cpp-arm"
    exec qemu-aarch64 -R 8G -L /usr/aarch64-linux-gnu "$out/cpp-arm"
fi
cargo build --locked --release -p inline-hook
dir="$PWD/target/release"
link=(-L"$dir" -linline_hook -Wl,-rpath,"$dir")
cc -Iinclude -O2 "$src/c_edge.c" -rdynamic -ldl -pthread -o "$out/c"
"$out/c" "$dir/libinline_hook.so"
g++ -Iinclude -O2 "$src/cpp_unwind.cpp" "${link[@]}" -o "$out/cpp"
"$out/cpp"
# This implementation treats signal CFI as a real kernel signal context.
g++ -Iinclude -O2 "$src/cpp_unwind.cpp" -Wl,--no-as-needed -l:libunwind.so.8 \
    "${link[@]}" -o "$out/cpp-unwind"
"$out/cpp-unwind"
rustfmt --edition 2021 --check "$src/rust_unwind/main.rs"
rustc --edition 2021 -C panic=unwind -O "$src/rust_unwind/main.rs" -L "$dir" \
    -l inline_hook -C link-arg=-Wl,-rpath,"$dir" -o "$out/rust"
"$out/rust"
shared() {
    cc -O2 -shared -fPIC -Iinclude "$src/native.c" "${link[@]}" "$@"
}
shared -o "$out/libfixture.so"
(cd "$src/go_goroutines" && CGO_LDFLAGS="-L$dir -Wl,-rpath,$dir -L$out -lfixture -Wl,-rpath,$out" go run .)
PYTHONPATH=bindings/python python3 -B "$src/python_ctypes.py" "$out/libfixture.so" "$dir/libinline_hook.so"
shared -DNODE -I/usr/include/node -o "$out/probe.node"
node "$src/node_v8.mjs" "$out/probe.node"
jdk=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")
shared -DJVM -I"$jdk/include" -I"$jdk/include/linux" -o "$out/jni.so"
javac -d "$out" "$src/JavaJniTest.java"
java -cp "$out" JavaJniTest "$out/jni.so"
