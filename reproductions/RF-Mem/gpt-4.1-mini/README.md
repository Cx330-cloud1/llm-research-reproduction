# RF-Mem 第二轮复现实验

## 实验概述

本实验将 RF-Mem 适配至 PersonaMem 数据集，
使用 GPT-4.1-mini 作为生成模型，
分别完成 32K、128K 和 1M 三个规模的问答评估。

实验完成日期：2026-12-12。

## 实验结果

| 数据集 | 样本数 | 正确数 | 错误数 | Accuracy |
|---|---:|---:|---:|---:|
| PersonaMem 32K | 589 | 366 | 223 | 62.1392% |
| PersonaMem 128K | 2727 | 1435 | 1292 | 52.6219% |
| PersonaMem 1M | 2674 | 1202 | 1472 | 44.9514% |
| 总计 | 5990 | 3003 | 2987 | 50.1336% |

## 实验配置

- LLM：GPT-4.1-mini
- API 服务：AGICTO
- Embedding：multi-qa-MiniLM-L6-cos-v1
- GPU：NVIDIA RTX 5090
- Top-K：10
- B：3
- F：3
- Alpha：0.8
- Tau：0.20
- Temperature：0.0
- Top-p：0.9
- Seed：42
- API 并发：5
- Batch size：10

## 结果审计

三个数据规模均通过完整性审计。

- 有效结果：5990
- 缺失样本：0
- 重复样本：0
- 空响应：0

逐题评分的独立复核和历史运行配置一致性审计尚未完成。

## 目录说明

- 32k/：32K 汇总指标
- 128k/：128K 汇总指标
- 1m/：1M 汇总指标
- summary_metrics.json：总体结果
- experiment_config.json：实验配置
- requirements-lock.txt：归档时的 Python 环境版本
- code/：实验代码及运行脚本

## 复现方式

运行脚本沿用 AutoDL 目录结构。

将 PersonaMem 数据集放置于：

/root/autodl-tmp/datasets/PersonaMem/data/

将代码放置于：

/root/autodl-tmp/paper_repro/RF-Mem-personamem/

配置 OPENAI_API_KEY 环境变量后，
执行 bash run_all_api.sh。

如需无人值守运行，可使用 run_rf_auto_guard_v2.sh。
该脚本包含自动关机操作，仅适用于专用实验实例。

## 实验说明

本轮实验采用断点续跑机制。
运行期间曾发生 API 地址配置错误、请求失败、
重复进程冲突及自动关机路径错误。

最终结果通过样本完整性检查。
未将空模型响应作为有效结果计入准确率。

本目录与第一轮本地 Qwen 实验独立归档。

公开仓库不包含 API 密钥、原始对话、
逐题预测结果、私有缓存及模型权重。
