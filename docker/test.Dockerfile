# Test/benchmark image: the production backend image plus dev tools, synthetic-data deps and (optionally) PaddleOCR.
# Used for the Tesseract and PaddleOCR integration tests and the OCR benchmark, so the host stays untouched.
#   docker build -f docker/test.Dockerfile -t table-extraction-ai-test .
FROM table-extraction-ai-backend:latest
USER root
ARG EXTRAS="dev,synthetic,paddle"
RUN pip install --no-cache-dir "/srv/backend[${EXTRAS}]" apted lxml
ENV PYTHONPATH=/repo:/repo/backend HF_HOME=/models
WORKDIR /repo/backend
USER app
ENTRYPOINT []
CMD ["python", "-m", "pytest", "-q"]
