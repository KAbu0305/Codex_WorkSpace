---
title: RKNN three-core stream FPS results
date: 2026-07-09
tags:
  - RKNN
  - RK3588
  - FastestDet
  - benchmark
---

# RKNN 三核 stream FPS 测试结果

## 测试口径

- 板端目录：`/home/cat/RemoteSensing`
- Stream 脚本：`rknn_fastestdet_fpseval.py`
- 输入数据：`./dataset/val`，共 130 张验证图片循环回放
- 运行模式：三核并行 stream
- NPU worker：`--num-cores 3`
- 输入队列：`--queue-size 8`
- 流式输入帧数：`--stream-frames 300`
- 丢帧策略：队列满时丢最旧帧，保留最新帧
- DMC：运行期间临时设置 `min=max=1848000000`，结束后恢复运行前配置
- `can_keep_up` 判定：无丢帧，且 `processed_frames == input_frames`

## FP16 模型结果

模型：`FastestDet_FP16.rknn`

| target FPS | processed | dropped | drop rate | processed FPS | p95 latency | mean infer | can_keep_up |
|---:|---:|---:|---:|---:|---:|---:|---|
| 60 | 300/300 | 0 | 0.00% | 59.80 | 58.88 ms | 32.25 ms | YES |
| 100 | 300/300 | 0 | 0.00% | 99.88 | 54.47 ms | 28.09 ms | YES |
| 160 | 223/300 | 77 | 25.67% | 115.47 | 62.69 ms | 25.01 ms | NO |
| 200 | 181/300 | 119 | 39.67% | 115.97 | 58.29 ms | 24.44 ms | NO |

结论：FP16 在三核并行 stream 下可以稳定跟上 100 FPS；160 FPS 开始明显丢帧。有效处理能力约 115 FPS。

## INT8 模型结果

模型：`FastestDet.rknn`

| target FPS | processed | dropped | drop rate | processed FPS | p95 latency | mean infer | can_keep_up |
|---:|---:|---:|---:|---:|---:|---:|---|
| 60 | 300/300 | 0 | 0.00% | 59.24 | 34.82 ms | 16.35 ms | YES |
| 100 | 300/300 | 0 | 0.00% | 99.27 | 48.48 ms | 19.92 ms | YES |
| 160 | 279/300 | 21 | 7.00% | 145.99 | 60.33 ms | 19.47 ms | NO |
| 200 | 226/300 | 74 | 24.67% | 146.18 | 53.35 ms | 19.17 ms | NO |

结论：INT8 有效处理能力约 146 FPS，比 FP16 更快，但 160 FPS 仍然不能无丢帧稳定跟上。

## 精度结果

同一套 `eval` 验证集口径：

| 模型 | mAP@0.50 | Recall@0.50 | Micro Recall |
|---|---:|---:|---:|
| INT8 `FastestDet.rknn` | 0.3653 | 0.5351 | 0.5023 |
| FP16 `FastestDet_FP16.rknn` | 0.6636 | 0.7850 | 0.7459 |

## 模型选择建议

优先选择 FP16。理由：

- FP16 在 100 FPS 下已经无丢帧，可以满足当前三核 stream 实时需求。
- FP16 精度明显高于 INT8，mAP@0.50 从 0.3653 提升到 0.6636。
- INT8 虽然吞吐更高，但 160 FPS 仍然会丢帧，且精度损失较大。

只有在目标更偏向吞吐、可以接受明显精度下降和少量丢帧时，才考虑 INT8。

## 运行命令

FP16：

```bash
cd /home/cat/RemoteSensing
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet_FP16.rknn --target-fps 60  --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet_FP16.rknn --target-fps 100 --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet_FP16.rknn --target-fps 160 --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet_FP16.rknn --target-fps 200 --stream-frames 300 --queue-size 8 --num-cores 3
```

INT8：

```bash
cd /home/cat/RemoteSensing
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet.rknn --target-fps 60  --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet.rknn --target-fps 100 --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet.rknn --target-fps 160 --stream-frames 300 --queue-size 8 --num-cores 3
python3 rknn_fastestdet_fpseval.py --rknn ./FastestDet.rknn --target-fps 200 --stream-frames 300 --queue-size 8 --num-cores 3
```

精度评估：

```bash
cd /home/cat/RemoteSensing
python3 rknn_fastestdet_fpseval.py --eval --rknn ./FastestDet.rknn --data-dir ./dataset/val --print-interval 0
python3 rknn_fastestdet_fpseval.py --eval --rknn ./FastestDet_FP16.rknn --data-dir ./dataset/val --print-interval 0
```
