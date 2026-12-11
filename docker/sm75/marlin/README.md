# SM75 NVFP4 Marlin 数值修复

本目录的四个实现文件原样取自 vLLM 2080 Ti Definitive Edition 的 [PR #286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286)，合入提交为 `f99842400d6e574ed6fd87313221bf533fd024f4`。上游项目作者为 `github.com/weicj`，问题隔离与原始复现来自 `jemitoburt`。保留 Apache-2.0 来源与上游 vLLM 许可证。

修复将 NVFP4 的全局缩放和路由权重乘法保留在 FP32 中，在最后一次转换到 FP16。调度范围限于上游规定的无偏置 FP16 NVFP4 GEMM2、FP32 归约和非原子累加，其他计算路径保持原样。它不通过替换 NaN、降低模型精度、截短输入或放松语法约束处理错误。

`cilai-meter/Dockerfile.marlin` 在现役固定镜像上构建这一最小增量，不升级其他模型实现、调度或模型权重。实际切换前后须完成旧内核溢出复现、新内核正负值及多专家数值对照、CUDA Graph 回放、原功能与历史计量回查，最后从原长会话验证正文、NaN 计数和实际缓存。
