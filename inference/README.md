# pi05_libero 单卡 MUSA 推理

官方OpenPI保持原样，环境配置、转换和推理入口均由本patch提供。

## 一、环境与材料下载

| 材料 | 版本 / 下载地址 |
| --- | --- |
| 镜像 | `sh-harbor.mthreads.com/mt-ai/training-framework-torch211:openai_20261119`，digest `sha256:a49c4bd470943ee6ae9e3c0805428e13ee3bf191c76027a85209ff433accb201` |
| 驱动 | MUSA 5.3.0-server；安装包下载链接待交付方提供 |
| MTML | 2.5.0-linux，须与上述驱动配套；下载链接待交付方提供 |
| 容器工具 | mt-container-toolkit 2.1.0-1，Docker runtime为mthreads；下载链接待交付方提供 |
| OpenPI | [官方固定版本215abfb](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) |
| MUSA patch | [客户交付仓库](https://github.com/wangmx17/openpi_musa_patch/tree/codex/pi05-inference)，当前使用PR分支codex/pi05-inference |
| TorchVision MUSA源码 | [固定提交ZIP](https://sh-code.mthreads.com/ai/torchvision/-/archive/2e3d7d67b407f20ac94c5a62fd74aea254902b65/torchvision-2e3d7d67b407f20ac94c5a62fd74aea254902b65.zip)，需要代码站权限 |
| pi05_libero权重 | [官方对象列表](https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_libero%2F)，`gs://openpi-assets/checkpoints/pi05_libero`；完整目录放入patch的`data/checkpoints/pi05_libero/` |
| Tokenizer | [下载paligemma_tokenizer.model](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)，放入patch的`data/cache/openpi/big_vision/paligemma_tokenizer.model` |

镜像和TorchVision源码需要相应访问权限。驱动等三个安装包的客户下载地址尚需补齐；下述流程从宿主机已装好上述驱动和容器运行时开始。安装5.3.0驱动后需配套重装MTML 2.5.0，否则可能出现`error initializing MTML: unknown error`。

## 二、准备源码并启动容器

以下`/data/pi05`是统一的客户部署示例目录。先在宿主机执行：

```bash
mkdir -p /data/pi05
cd /data/pi05
git -c http.version=HTTP/1.1 clone https://github.com/Physical-Intelligence/openpi.git
git -C openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi submodule update --init --recursive
git clone --branch codex/pi05-inference https://github.com/wangmx17/openpi_musa_patch.git
mkdir -p openpi_musa_patch/downloads
```

将第一章的TorchVision ZIP放入`openpi_musa_patch/downloads/`，保留原文件名。准备好第一章材料后，确认GPU空闲并创建新容器：

```bash
mthreads-gmi
docker run -dit --privileged --network=host --runtime=mthreads \
  --name pi05_inference -e MTHREADS_VISIBLE_DEVICES=all \
  -v /data/pi05:/data/pi05 --shm-size=80g \
  sh-harbor.mthreads.com/mt-ai/training-framework-torch211@sha256:a49c4bd470943ee6ae9e3c0805428e13ee3bf191c76027a85209ff433accb201 \
  /bin/bash
docker exec -it pi05_inference bash
cd /data/pi05/openpi_musa_patch
```

后续命令均在此容器、此目录执行。

## 三、配置依赖

```bash
bash inference/setup.sh
```

脚本使用系统Python 3.10，无需虚拟环境，依次完成：

1. 保留镜像自带Torch/torch_musa 2.11.0.post2及Triton 3.2.0，按`inference/requirements.txt`安装固定依赖，使用`--no-deps`避免替换MUSA框架。
2. 自动下载[LeRobot固定提交](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5)并安装。
3. 校验TorchVision ZIP，恢复缺失源码并编译0.26.0.post1版本；构建辅助环境使用setuptools 80.9.0，系统版本保留84.0.0。
4. 安装Transformers 4.53.2并应用官方OpenPI提供的模型替换文件；修改的是容器依赖包，官方OpenPI仓库文件保持原样。
5. 检查环境导入，保存依赖检查结果。

主要固定依赖：Transformers 4.53.2、JAX/jaxlib 0.5.3（CPU）、Flax 0.10.2、Orbax-checkpoint 0.11.13、NumPy 1.26.4、datasets 2.21.0、sentencepiece 0.2.0、safetensors 0.5.3。完整版本见[inference/requirements.txt](https://github.com/wangmx17/openpi_musa_patch/blob/codex/pi05-inference/inference/requirements.txt)。Python包通过镜像配置的PyPI索引下载。

部分包存在元数据约束冲突，结果保存于`cache/deps/pip-check.txt`。Python 3.10兼容处理由入口自动完成，不需要修改官方源码的Python版本声明。

## 四、转换权重

只需执行一次：

```bash
python inference/convert_pi05_musa.py
```

转换使用CPU，默认输出`data/checkpoints/pi05_libero_pytorch/`，已有目录不会覆盖。转换成功后再次使用时可直接进入下一步。转换器位于patch中，不修改官方OpenPI源码。

## 五、开始推理

```bash
bash inference/run.sh
```

默认使用物理GPU0、BF16、batch=1、10步去噪，每次输出10×7动作。脚本使用固定合成观测，完成首次调用后预热10次、测量100次；结果保存于`data/results/`，终端打印平均Latency、P95和动作预测频率。

使用GPU1：

```bash
MUSA_VISIBLE_DEVICES=1 bash inference/run.sh
```

使用实际观测：

```bash
bash inference/run.sh --observation observation.npz
```

NPZ包含外部相机RGB `observation/image`、腕部相机RGB `observation/wrist_image`（均uint8 H×W×3）、8维有限状态`observation/state`和字符串`prompt`。CPU绑核默认0–7、线程数8；其他拓扑可用`PI05_CPU_CORES`指定。

## 六、开箱性能

2026年12月1日，在单张MTT S5000 80GiB、上述镜像与依赖、新容器中运行本指南的默认命令：

| 指标 | 实测结果 |
| --- | ---: |
| 平均推理延迟 Latency | 129.01 ms |
| P95延迟 | 129.77 ms |
| 动作预测频率 | 7.75 Hz |
| 首次调用耗时，不含模型加载 | 91.97 s |

条件：BF16、batch=1、10步去噪、固定合成观测和seed=0，首次调用后预热10次，测量100次。所有输出为有限的10×7动作。

Latency覆盖预处理、模型前向和动作回CPU，不包括模型加载、首次调用、网络或仿真。首次调用需额外准备时间，不能用稳态延迟替代。合成观测性能不代表LIBERO任务成功率。
