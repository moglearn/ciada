# Ciada with every optional text package, for: docker run --rm -v "$PWD:/work" ghcr.io/moglearn/ciada clip.wav script.txt en -o clip.srt
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY ciada ./ciada
RUN python -m venv /opt/ciada && /opt/ciada/bin/pip install --no-cache-dir ".[all]"
# Fails here, not at someone's first Japanese recording, if the dictionary were not inside the package.
RUN /opt/ciada/bin/python -c "import pyopenjtalk; pyopenjtalk.g2p('今日')"

FROM python:3.12-slim
# No usage reports from ONNX Runtime; PyThaiNLP keeps no folder of its own, which it could not make for a user without a home.
ENV ORT_DISABLE_TELEMETRY=1 PYTHAINLP_READ_ONLY=1
COPY --from=build /opt/ciada /opt/ciada
RUN mkdir /work && chmod 777 /work
WORKDIR /work
ENTRYPOINT ["/opt/ciada/bin/ciada"]
CMD ["--help"]
