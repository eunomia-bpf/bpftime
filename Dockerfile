FROM ubuntu:24.04
WORKDIR /bpftime

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates curl xz-utils pkg-config \
        libelf-dev zlib1g-dev libboost-dev clang llvm python3
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
        sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH="/root/.cargo/bin:/root/.bpftime:${PATH}"

COPY . .
RUN git submodule update --init --recursive && make deps
RUN cargo build --workspace --release --locked --offline && make install
RUN cargo test --workspace --locked --offline && make -C example/runtime_library test
