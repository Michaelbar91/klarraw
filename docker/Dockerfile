# Bauen im Projektordner: docker build -t klarraw:latest -f docker/Dockerfile .
# Beide Grundlagen sind dasselbe Debian; die grosse bringt Compiler und Perl-Module mit.
FROM python:3.13-trixie@sha256:c755b9da2bbf247d2ee0b9ea65436657f28b6e16fe086a8f5a3db99eea1d46de AS build
WORKDIR /b
COPY native/klar.c docker/exiftool.py ./
RUN gcc -O3 -march=x86-64-v2 -shared -fPIC -Wall -Wextra -s -o libklar.so klar.c -lm \
 && python exiftool.py /b/exiftool

# Intels Treiber fuer NPU und Grafikeinheit, in den Fassungen, die zusammen freigegeben sind
FROM build AS treiber
WORKDIR /t
ADD --checksum=sha256:884a461b152281f259cd6759a8ae17a77968712b939543607360ec562d4741fc https://github.com/intel/linux-npu-driver/releases/download/v1.39.1/linux-npu-driver-v1.39.1.20261119-44517102376-ubuntu2404.tar.gz npu.tar.gz
ADD --checksum=sha256:9d54a23957cb695a9602d389e70d124b3734331a732e7e20074bb6894e221d22 https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/intel-opencl-icd_26.44.40734.8-0_amd64.deb gpu/
ADD --checksum=sha256:053fceadb84a1d2f9a30a0d1bc9b16424b3f1a90cc49900fcd80aadcf25c8a4d https://github.com/intel/compute-runtime/releases/download/26.44.40734.8/libigdgmm12_22.10.2_amd64.deb gpu/
ADD --checksum=sha256:552916f771d8ec69a04e88f7c5a760f29c9cb2302dbf721ebde2144eae94817f https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-core-2_2.43.9+23453_amd64.deb gpu/
ADD --checksum=sha256:aec09bf2e1f30f6bfb79597a42b3f7d9935c5835c5cfbf863f28ceff48fc88d6 https://github.com/intel/intel-graphics-compiler/releases/download/v2.43.9/intel-igc-opencl-2_2.43.9+23453_amd64.deb gpu/
# ohne intel-fw-npu: die Firmware laedt der Server, nicht der Container
RUN tar -xf npu.tar.gz && mkdir /x \
 && for d in intel-level-zero-npu_*.deb intel-driver-compiler-npu_*.deb gpu/*.deb; do dpkg-deb -x "$d" /x || exit 1; done \
 && rm -rf /x/lib

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends libze1 libtbb12 ocl-icd-libopencl1 \
 && rm -rf /var/lib/apt/lists/* /var/log/apt /var/log/dpkg.log
COPY --from=treiber /x/usr /usr
COPY --from=treiber /x/etc/OpenCL /etc/OpenCL
COPY docker/requirements.txt /tmp/
RUN pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: --root-user-action=ignore -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt \
 && ln -s /usr/lib/x86_64-linux-gnu/libopenvino_intel_npu_compiler*.so /usr/local/lib/python3.13/site-packages/openvino/libs/ \
 && ldconfig
COPY --from=build /usr/share/perl /usr/share/perl
COPY --from=build /usr/lib/x86_64-linux-gnu/perl /usr/lib/x86_64-linux-gnu/perl
COPY --from=build /b/exiftool /opt/exiftool
COPY klarraw /app/klarraw
COPY tests /app/tests
COPY README.md LICENSE THIRD_PARTY.md docker/entrypoint.sh /app/
COPY native /app/native
COPY docker /app/docker
COPY --from=build /b/libklar.so /app/klarraw/
RUN ln -s /opt/exiftool/exiftool /usr/local/bin/exiftool \
 && chmod 755 /app/entrypoint.sh /opt/exiftool/exiftool \
 && python -m compileall -q /app/klarraw
WORKDIR /app
ENV KLARRAW_HOST=0.0.0.0 KLARRAW_PORT=8750 KLARRAW_ROOTS=/bilder:/ausgabe KLARRAW_DATA=/daten ORT_DISABLE_TELEMETRY=1 \
    HOME=/daten PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PUID=99 PGID=100 UMASK=002
EXPOSE 8750
HEALTHCHECK --interval=60s --timeout=10s --start-period=20s CMD ["python", "-c", "import os, urllib.request as u; u.build_opener(u.ProxyHandler({})).open('http://127.0.0.1:' + os.environ['KLARRAW_PORT'] + '/health', timeout=8)"]
LABEL org.opencontainers.image.source="https://github.com/Michaelbar91/klarraw" org.opencontainers.image.title="KlarRaw" org.opencontainers.image.licenses="GPL-3.0-or-later"
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "-m", "klarraw"]
