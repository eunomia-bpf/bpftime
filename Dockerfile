FROM ubuntu:24.04
WORKDIR /bpftime

RUN apt-get update && apt-get install -y --no-install-recommends \
        libelf1 libelf-dev libssl-dev zlib1g-dev make cmake git libboost1.74-all-dev \
        binutils-dev libyaml-cpp-dev gcc g++ ca-certificates curl

# no_std Rust runtime (runtime/ itself is the Rust crate): an offline static
# archive with zero external crates, so the toolchain alone is sufficient.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH="${PATH}:/root/.cargo/bin"

COPY . .

RUN git submodule update --init --recursive

ENV BPFTIME_VM_NAME=llvm 
ENV LLVM_DIR=/usr/lib/llvm-16/lib/cmake/llvm
ENV PATH="${PATH}:/usr/lib/llvm-16/bin"

RUN rm -rf build && mkdir build && cmake -Bbuild \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_C_COMPILER=/usr/lib/llvm-16/bin/clang \
    -DCMAKE_CXX_COMPILER=/usr/lib/llvm-16/bin/clang++ \
    -DLLVM_CONFIG=/usr/lib/llvm-16/bin/llvm-config \
    -DLLVM_DIR=/usr/lib/llvm-16/lib/cmake/llvm

RUN cd build && make -j$(nproc)
RUN cd build && make install
ENV PATH="${PATH}:/root/.bpftime/"
