FROM ubuntu:24.04
WORKDIR /bpftime

RUN apt-get update && apt-get install -y --no-install-recommends \
        libelf1 libelf-dev libssl-dev zlib1g-dev make cmake git libboost1.74-all-dev \
        binutils-dev libyaml-cpp-dev gcc g++ ca-certificates curl \
        clang-16 llvm-16 llvm-16-dev

# no_std Rust runtime crate (runtime/Cargo.toml) builds fully offline at CMake time
# Retry: the dist CDN occasionally refuses the first connection during the
# image build; rustup itself never needs to modify PATH (the ENV below does).
RUN if ! command -v cargo >/dev/null 2>&1; then \
        for attempt in 1 2 3; do \
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
                sh -s -- -y --no-modify-path --profile minimal --default-toolchain stable && break; \
            echo "rustup install attempt ${attempt} failed; retrying" 1>&2; sleep 10; \
        done; \
        test -x /root/.cargo/bin/cargo; \
    fi
ENV PATH="/root/.cargo/bin:${PATH}"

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
