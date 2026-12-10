FROM python:3.11-slim
RUN pip install --no-cache-dir jupyterlab requests pandas
WORKDIR /work
COPY . /work
ENV API_URL=http://api:8000
EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root", "--ServerApp.token=bbc", "--ServerApp.root_dir=/work"]
