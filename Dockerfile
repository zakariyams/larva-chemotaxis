FROM python:3.13-slim
WORKDIR /app
COPY requirements-lock.txt requirements-dashboard.txt ./
RUN pip install --no-cache-dir -r requirements-dashboard.txt
COPY environment/ environment/
COPY connectome/ connectome/
COPY agents/ agents/
COPY rl/ rl/
COPY dashboard/ dashboard/
COPY data/raw/ data/raw/
COPY data/results/ data/results/
RUN useradd --create-home lab
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib
USER lab
EXPOSE 8000
CMD ["python", "-m", "dashboard", "--host", "0.0.0.0", "--port", "8000"]
