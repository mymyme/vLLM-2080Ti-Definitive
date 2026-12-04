ARG BASE_IMAGE=vllm-2080ti:0.3.2-vllm0.34.0
FROM ${BASE_IMAGE}
ENV VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_RUST_FRONTEND=0 \
    VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 VLLM_ENGINE_READY_TIMEOUT_S=900
COPY checkpoint.py serve.py /opt/tech2wild/
COPY model.patch /opt/tech2wild/
RUN set -eu; site="$(python3 -c 'import importlib.metadata as m; print(m.distribution("vllm").locate_file(""))')"; \
    patch --batch --forward --fuzz=0 -p1 -d "$site" < /opt/tech2wild/model.patch; \
    cp /opt/tech2wild/checkpoint.py "$site/vllm/models/qwen4_exp/nvidia/tech2wild_checkpoint.py"; \
    python3 -m py_compile "$site/vllm/models/qwen4_exp/nvidia/model.py" /opt/tech2wild/*.py
ENTRYPOINT ["python3", "/opt/tech2wild/serve.py"]
