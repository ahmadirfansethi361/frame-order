FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY order.py ./
# Smoke test at build time: fail the build, not the run, if something is broken.
COPY examples ./examples
RUN python order.py examples/digits | wc -l | grep -qx 5
CMD ["python", "order.py", "/frames"]
