# 官方 swebench 评分脚本只支持 Linux；在容器里跑，通过挂载的 docker.sock 启动实例容器。
FROM python:3.11-slim
RUN pip install --no-cache-dir swebench==5.0.2
WORKDIR /work
