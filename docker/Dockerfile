# Bauen im Projektordner: docker build -t klarraw:latest -f docker/Dockerfile .
# Beide Grundlagen sind dasselbe Debian; die grosse bringt Compiler und Perl-Module mit.
FROM python:3.13-trixie@sha256:c755b9da2bbf247d2ee0b9ea65436657f28b6e16fe086a8f5a3db99eea1d46de AS build
WORKDIR /b
COPY native/klar.c docker/exiftool.py ./
RUN gcc -O3 -march=x86-64-v2 -shared -fPIC -Wall -Wextra -s -o libklar.so klar.c -lm \
 && python exiftool.py /b/exiftool

FROM python:3.13-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
COPY docker/requirements.txt /tmp/
RUN pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: --root-user-action=ignore -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt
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
