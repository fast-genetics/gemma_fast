# gemma_fast, built from source. From the repository root:
#   docker build -f container/Dockerfile -t gemma_fast .
#   docker run --rm -v "$PWD":/data -w /data gemma_fast -bfile mydata -gk 1 -o mydata
# Not built yet: no container tool was at hand when this recipe was written. The first build
# is that of the first release (.github/workflows/release.yml, job container).
FROM rust:1-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src
# selftest has bundled cases compiled in: their data, GEMMA's stored output, and the
# relationship matrix of the example
COPY tests/key/data ./tests/key/data
COPY tests/key/expected ./tests/key/expected
COPY examples/expected ./examples/expected
RUN cargo build --release --locked

FROM debian:bookworm-slim
COPY --from=build /src/target/release/gemma_fast /usr/local/bin/gemma_fast
ENTRYPOINT ["gemma_fast"]
