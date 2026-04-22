FROM 763104351884.dkr.ecr.eu-central-1.amazonaws.com/pytorch-inference:2.3.0-gpu-py311

WORKDIR /app

RUN pip install --no-cache-dir \
    batchgenerators \
    boto3 \
    nibabel \
    numpy \
    scikit-learn \
    simpleitk \
    acvl-utils \
    dynamic-network-architectures \
    pandas \
    matplotlib \
    seaborn \
    tifffile \
    graphviz

COPY ./nnUNet-2.2 ./nnUNet-2.2
COPY ./knee3d ./knee3d
COPY ./plan_files ./plan_files
COPY ./start.sh ./start.sh

RUN pip install --no-cache-dir -e ./nnUNet-2.2
RUN chmod +x ./start.sh

ENV PYTHONPATH="/app/nnUNet-2.2:${PYTHONPATH}"
ENV AWS_DEFAULT_REGION="eu-central-1"
ENV STUNET_WORKDIR="/opt/ml/processing/stunet-workdir"

ENTRYPOINT ["./start.sh"]
