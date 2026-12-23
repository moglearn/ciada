# Ciada with every optional text package, for: docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY ciada ./ciada
RUN python -m venv /opt/ciada && /opt/ciada/bin/pip install --no-cache-dir ".[all]"
# The Japanese dictionary is fetched on first use, so it is fetched now: the image needs no network when it runs.
RUN /opt/ciada/bin/python -c "import pyopenjtalk; pyopenjtalk.g2p('今日')"

FROM python:3.12-slim
COPY --from=build /opt/ciada /opt/ciada
RUN mkdir /work && chmod 777 /work
WORKDIR /work
ENTRYPOINT ["/opt/ciada/bin/ciada"]
CMD ["--help"]
