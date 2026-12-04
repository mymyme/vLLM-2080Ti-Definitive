# Tech2wild Qwen4 双 T10 实验

本分支基于 [weicj 的 vLLM 2080 Ti Definitive Edition v0.3.2](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.2) 和 [上游 vLLM v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)。实验目标是使用两张 16 GiB SM75 T10 运行 [Tech2wild 的 Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE/tree/ee8dacf40c7a45f43a4ede1843499e99cbfb09b1)。原作者公布的结果来自双 RTX 3090。双 T10 的加载、生成质量、显存峰值和性能均待实测。

## 运行方式

在持有完整模型的独立 Linux AMD64 测试主机上，从仓库根目录执行。模型目录需要包含发布版中的 34 个分片、索引、处理器和 tokenizer-compat 子目录。如果使用 Hugging Face 缓存快照，请导出完整本地目录，或确保其链接指向的文件在容器挂载范围内。容器需要可锁定的主机内存，单是 FP8 PLE 表约占 19.1 GiB。

```bash
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE \
  --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 --local-dir /data/models/tech2wild-qwen4
./build.sh
docker build --platform linux/amd64 -t tech2wild-qwen4-sm75:0.3.2 experiments/tech2wild-qwen4
docker run --rm -v /data/models/tech2wild-qwen4:/checkpoint:ro \
  tech2wild-qwen4-sm75:0.3.2 /checkpoint --check-only
```

下面的卡号指独立测试主机上的两张空闲 T10。服务器只监听宿主机回环地址。首次仅开一路，用文本和单图各验证一次。结束该实验容器后，把同一命令的 `--max-num-seqs` 改为 `6`，再运行六路测试。

```bash
docker run --rm --name tech2wild-sm75-test --network host --ipc=host \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 \
  -v /data/models/tech2wild-qwen4:/checkpoint:ro \
  tech2wild-qwen4-sm75:0.3.2 /checkpoint --max-num-seqs 1
```

在同一台测试机的另一个终端运行客户端，输出路径需指向新的报告文件。

```bash
python3 experiments/tech2wild-qwen4/bench.py smoke --output smoke-01.json
# 将实验容器以 --max-num-seqs 6 重新启动，待 /v1/models 就绪后运行
python3 experiments/tech2wild-qwen4/bench.py six --output six-01.json
```

## 适配与测量

- 临时模型目录保留原始分片，核对索引、INT4 专家格式、FP8 PLE 形状和视觉标记。Qwen4Exp 加载器将两块超连接投影按训练顺序组合，再补齐至 16 行对齐。模型自带的聊天模板和分词器驱动 Qwen3VL 图像处理器。
- 启动使用两卡张量并行、FP16 激活、Marlin INT4 专家、主机内存驻留的 PLE 与 FlashQLA SM75 预填充。初始测量采用 eager 执行、8,192 上下文、1,024 分块、关闭思考与推测解码。每图像素上限默认为 524,288，可用 `--max-image-pixels` 调整。上下文用 `--max-model-len` 调整。对比不同版本时固定这些参数。
- 六个请求同步发出，每个请求有九张有序色卡。第四路包含一张 2048×1536 原图，第五路附带较长文本。可用 `--long-text` 指定同一份 UTF-8 测试文本。服务端关闭前缀缓存和图像预处理缓存。
- 每路分别记录首个非空内容或推理增量、首个可见正文增量、总耗时、输入与输出 token 数。六路都正常结束并给出正确顺序后，报告输出两种首字延迟的中位数与最慢值，以及整批输出 token 数除以首个请求发出至最后一个请求结束的墙钟秒数。失败会保留在报告中。跨机器对比时固定运行轮次、样本、图片像素预算，并注明预热情况。

本地 CPU 回归用 `python3 -m unittest discover -s experiments/tech2wild-qwen4`，需要 PyTorch、Pillow 和 safetensors。模型、上游 vLLM 及 weicj 项目各自的许可证与署名继续适用。
