# Test image for tests/test_eval_sh.py: Halo's public vLLM image with the `vllm` stand-in first on PATH.
ARG BASE
FROM ${BASE}
COPY vllm /opt/fake-vllm/vllm
ENV PATH=/opt/fake-vllm:$PATH
