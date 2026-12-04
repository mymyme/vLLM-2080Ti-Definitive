# 双 T10 的 Qwen4 图文基线与对照

基线使用 [weicj 的 v0.3.3](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.3.3) 和上游 vLLM v0.34.0。RadixArk NVFP4 的双卡单路配置有上游 T10 实测。六槽位实验配置和 Tech2wild W4A16 对照等待独立双 T10 验证。[上游双卡记录](../../profiles/2xT10/README.zh-CN.md)

| 启动方式 | 模型配置 | 服务端槽位 / 每请求上下文 | 回环端口 |
| --- | --- | --- | --- |
| RadixArk `baseline` | NVFP4、DFlash2 七个草稿 token、主模型 FP8 KV、CUDA Graph、内存 Engram | 1 / 106,496 | 18940 |
| RadixArk `comparison` | 同一引擎与权重，使用多路实验参数 | 6 / 8,192 | 18940 |
| Tech2wild 对照 | 对称 INT4 专家、FP16 激活、FP8 PLE 驻留主机内存、eager、关闭推测解码 | 6 / 8,192 | 18941 |

两种六槽位配置统一使用 TP2、1,024 个预填充分块 token、每请求最多九图、每图 524,288 像素上限，关闭前缀缓存与图像处理器缓存。客户端关闭思考。解码方式、KV 精度及权重仍有差异，因此结果反映两套服务的整体表现。

## 独立测试机的启动入口

在独立 Linux AMD64 测试机上从仓库根目录构建，卡号按实际空闲设备替换。两套模型轮流使用同一对卡。分片和 Hugging Face 链接目标需在容器挂载范围内，主机应能锁定约 19.1 GiB 的 PLE 表并有余量运行其他组件。

```bash
./build.sh
exp=experiments/tech2wild-qwen4
target=/data/models/radixark-qwen4-nvfp4
draft=/data/models/radixark-qwen4-dflash2
control=/data/models/tech2wild-qwen4
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 --local-dir "$target"
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir "$draft"
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --revision ee8dacf40c7a45f43a4ede1843499e99cbfb09b1 --local-dir "$control"
```

先用 `baseline` 重现上游单路配置。以下两条只打印参数。实际启动时去掉末尾的 `--print-config`。完成单路检查并结束该实验实例后，用 `comparison` 启动四档压测所需的六槽位实例。日志和状态位于独立实验目录，可用 `QWEN4_EXPERIMENT_LOG_DIR` 更换。

```bash
bash "$exp/radixark.sh" baseline "$target" "$draft" 0,1 --print-config
bash "$exp/radixark.sh" comparison "$target" "$draft" 0,1 --print-config
```

对照镜像继承同一份 v0.3.3 基础镜像。其加载器校验 Tech2wild 的原始 INT4 权重分片与 FP8 表，沿用超连接投影拼接及模型自带的分词器与图文模板。

```bash
docker build --platform linux/amd64 -t tech2wild-qwen4-sm75:0.3.3 "$exp"
docker run --rm -v "$control:/checkpoint:ro" tech2wild-qwen4-sm75:0.3.3 /checkpoint --check-only
docker run --rm --name tech2wild-sm75-test --network host --ipc=host \
  --gpus '"device=0,1"' --ulimit memlock=-1:-1 -v "$control:/checkpoint:ro" \
  tech2wild-qwen4-sm75:0.3.3 /checkpoint --max-num-seqs 6
```

## 四档压测

在相应实验实例就绪后，从另一个终端运行。每次使用新的报告路径。先用同一套文本和单图题做预热与正确性检查，再在六槽位实例上运行 `sweep`。在单槽位实例上，可用 `--concurrency 1` 单独测单路。

```bash
exp=experiments/tech2wild-qwen4
python3 "$exp/bench.py" smoke --route radixark --output radixark-smoke-01.json
python3 "$exp/bench.py" sweep --output radixark-sweep-01.json
# 切换到 Tech2wild 实验实例后
python3 "$exp/bench.py" smoke --route tech2wild --output tech2wild-smoke-01.json
python3 "$exp/bench.py" sweep --route tech2wild --output tech2wild-sweep-01.json
```

- `sweep` 默认对 RadixArk 依次测 1、2、4、6 路。`--concurrency 2 4` 只测所选档位。`--base`、`--model` 可覆盖接口地址和服务名。原来的 `six` 仍用于一次六请求的短测，`six` 与 `smoke` 未指定模型路线时默认使用 Tech2wild。
- 每档发送相同的 12 个请求，六种用例各两次，每请求九张有序色卡。第四种用例含一张 2048×1536 原图，第五种带长文本。首批同步发出，每有请求完成就补发下一个。对照时固定 `--long-text`、`--max-tokens` 和预热状态；报告记录长文本摘要。
- 每请求记录首个非空文本或推理增量的延迟（`ttft_ms`）、首个非空白正文的延迟（`first_content_ms`）、完成时间和 token 用量。每档全部正确完成后报告两种延迟的中位数和最慢值。整档吞吐为完成 token 总数除以首个请求发出至最后一个流结束的墙钟秒数，单位为输出 token/s。
- 截断、缺少用量、流中断或图片顺序错误会记录到对应请求，失败档不生成有效汇总，其他档继续执行。含失败的报告返回非零退出状态。客户端并发数表示在途请求数，服务端可同时调度的请求数取决于实际启动的槽位与可用显存。

本地 CPU 回归可执行 `python3 -m unittest discover -s experiments/tech2wild-qwen4`，依赖 PyTorch、Pillow 和 safetensors。模型与引擎保留各自许可证和署名。
