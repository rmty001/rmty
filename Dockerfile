FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Shanghai

# ===== 1. apt 换源（加速）=====
RUN sed -i 's@archive.ubuntu.com@mirrors.tuna.tsinghua.edu.cn@g' /etc/apt/sources.list

RUN apt-get update && apt-get install -y \
    wget git bzip2 ca-certificates \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# ===== 2. 安装 miniconda =====
RUN wget -O /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

# ===== 3. 创建用户（华为云规范）=====
RUN useradd -m -d /home/ma-user -s /bin/bash -g 100 -u 1000 ma-user

WORKDIR /home/ma-user
COPY environment.yml .

# ===== 4. conda 加速 =====
RUN conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free && \
    conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge && \
    conda config --set show_channel_urls yes

# ===== 5. 安装 mamba（快很多）=====
RUN conda install -y mamba -c conda-forge

# ===== 6. 创建环境（关键优化）=====
RUN mamba env create -f environment.yml

# ===== 7. 切用户 =====
USER ma-user

ENV PATH /opt/conda/envs/wulingmono3d/bin:$PATH

RUN echo "conda activate wulingmono3d" >> ~/.bashrc