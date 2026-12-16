FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e
WORKDIR /opt/gemma
COPY gemma-0.98.5.gz .
RUN gunzip gemma-0.98.5.gz && echo "ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b  gemma-0.98.5" | sha256sum -c - && chmod +x gemma-0.98.5 && printf '#!/bin/sh\nOPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 exec /opt/gemma/gemma-0.98.5 "$@"\n' > /usr/local/bin/gemma && chmod +x /usr/local/bin/gemma
ENV LC_ALL=C TZ=UTC
RUN gemma -h | grep -q "GEMMA 0.98.5 (2021-08-25)"
