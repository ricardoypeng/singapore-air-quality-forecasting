# 独立的 NumPy 工作流

[English](NUMPY_WORKFLOW.md) | 简体中文

这是一套独立的手写工作流，**不会**修改原有的 sklearn/CatBoost 入口、注册表、Notebook、依赖配置或 checkpoint。

- 原工作流：[main.py](main.py)、[source/workflow.py](source/workflow.py)、[source/comparison.py](source/comparison.py)
- NumPy 工作流：[numpy_main.py](numpy_main.py)、[source/numpy_workflow.py](source/numpy_workflow.py)、[source/numpy_models](source/numpy_models/)

两套工作流仅共用准备好的数据、矩阵/特征 schema 以及预测评估指标。NumPy 工作流拥有独立的模型注册表、运行器、运行目录、manifest schema 和 Notebook。

## 安装

```bash
python -m pip install -r requirements-numpy.txt
python -B -m source.prepare
python -B -m source.prepare_recent_weather
python -B -m source.build_experiment_matrices
```

`requirements-numpy.txt` 不安装 sklearn、scipy 或 catboost。用于对照的第三方库 CatBoost Notebook 使用原有的 [requirements.txt](requirements.txt)，因为它本身就需要运行第三方库。

## 运行

```bash
# 查看独立的模型注册表与候选配置
python -B numpy_main.py --list-models
python -B numpy_main.py --dry-run

# 默认的 Ridge + 直方图提升（histogram boosting）组合
python -B numpy_main.py --output-dir tmp/_project/numpy-cli

# 运行单个指定模型，包括手写 CatBoost 变体
python -B numpy_main.py --models numpy_catboost --scopes five \
  --output-dir tmp/_project/numpy-catboost

# 运行单个固定候选/预算
python -B numpy_main.py --candidate numpy_catboost_five_depth6 --budget 500 \
  --scopes five --output-dir tmp/_project/numpy-catboost-500

# 分阶段运行：train、test、report
python -B numpy_main.py --stage train --output-dir tmp/_project/numpy-cli --resume
python -B numpy_main.py --stage test --output-dir tmp/_project/numpy-cli
# 抽样测试批次会与完整测试批次分开保存
python -B numpy_main.py --stage test --output-dir tmp/_project/numpy-cli --test-count 512 --seed 7
python -B numpy_main.py --stage report --output-dir tmp/_project/numpy-cli --sample-count 10
```

若运行中途中断，可带 `--resume` 重跑同一 `--output-dir`（已完成的候选经校验后直接复用，缺少 `validation_report.json` 的残缺候选目录会自动清理并重训；配置与哈希完全一致的已完成 manifest 和测试批次也会经校验后复用）。不带 `--resume` 时会拒绝写入已存在的运行目录或测试批次。`--threads` 用于控制 BLAS / `threadpoolctl` 线程上限，纯 NumPy 树循环本身为单线程执行。

默认输出目录为 `OUTPUT/numpy-workflow/cli`。两份 CatBoost 对照 Notebook 分别写入 `OUTPUT/numpy-workflow/catboost-handwritten` 和 `OUTPUT/numpy-workflow/catboost-library`，均与原有的 `checkpoints-v2` 运行目录相互独立。`OUTPUT` 沿用共享的 `source/experiment_paths.py` 矩阵位置。

## 单次运行流程

1. 加载共享的 `x_train`/`y_train`、验证集（validation）和测试集（test）划分。
2. 将训练限制在原有的 25,668 个训练起点上。
3. 按每个候选声明的 `training_cap` 进行拟合，在验证集上评估所有声明的预算，并保留 MSE 最低的预算。
4. 仅在模型的容量策略要求时重新拟合，对选定预算做快照，并为每个候选写入独立的 checkpoint。
5. 默认在完整测试集上评分（可通过 `--test-count` 抽取子集）。每组 seed 与 count 对应一个 `test/seed{seed}_count{count}/` 批次目录。运行器会在写完所有候选的数组和报告后再发布该批次；若该批次目录已存在，则会拒绝重复测试请求。使用 `--stage report` 导出已保存的批次，`--sample-count` 控制导出中的样例数量。
6. `--stage report` 会导出所有已保存的测试批次：`exports/comparison.csv`、`per_horizon.csv`、`predictions.csv`、`samples.json` 和 `summary.json`。各结果表会记录 `test_seed` 和 `test_count`；`summary.json` 将 `training_seed` 与 `test_batches` 分开记录；`samples.json` 会标明样例所使用的批次。

每个 checkpoint 都会连同候选配置和预算，将其 SHA-256 校验值写入 manifest。test/report 阶段在推理前会同时校验文件哈希与 checkpoint 载荷标识（payload identity），因此即使替换成另一个同宽度的候选 checkpoint 也会校验失败。复用不包含 checkpoint 标识的旧 manifest 需要重新训练。

NumPy 工作流在验证集上选择预算，而不是采用原工作流的按时间划分交叉验证（chronological CV）。这让独立运行器保持精简；而两份 CatBoost 对照 Notebook 则固定训练 500 棵树的预算。

## Notebook

| 语言 | 训练 | 测试对比 |
| --- | --- | --- |
| 简体中文 | [训练并保存 checkpoint](numpy_model_training.zh-CN.ipynb) | [测试与对照出图](numpy_model_test_comparison.zh-CN.ipynb) |
| English | [Train and save checkpoints](numpy_model_training.ipynb) | [Test and plot comparisons](numpy_model_test_comparison.ipynb) |

两种语言默认共用同一手写版运行目录。训练覆盖手写注册表中的全部算法以及东区、五区输入。测试加载已保存的 checkpoint，默认共用 512 个测试起点。可用 `SAMPLE_COUNT` 和 `TEST_SEED` 控制抽样，或用 `TEST_ORIGINS` 指定新加坡当地时间的测试起点。样例图把过去 24 小时的东区 PM2.5 输入和未来六小时的实际值、预测值画在一起。用 `PLOT_ORIGINS` 可以单独选择要展示的已评估起点。CatBoost 各配置训练耗时较长。

### CatBoost 专项对照

| 语言 | NumPy 手写版 | 第三方库参考版 |
| --- | --- | --- |
| 简体中文 | [手写版 CatBoost](numpy_catboost_handwritten.zh-CN.ipynb) | [第三方库版 CatBoost 与 JSON 校验](numpy_catboost_library.zh-CN.ipynb) |
| English | [Hand-written CatBoost](numpy_catboost_handwritten.ipynb) | [Library CatBoost + JSON check](numpy_catboost_library.ipynb) |

两份 Notebook 均采用相同的五区、depth 6、500 棵树、seed 42 配置，并在各自的运行目录中对完整的 3,818 个测试起点进行评分。第三方库 Notebook 会对照 CatBoost 原生推理与基于同一导出 JSON 的 NumPy 推理结果，并在导出时生成包含矩阵哈希、训练配置和模型哈希的 manifest。手写版 Notebook 仅在参考导出通过上述校验时，才会对比两个独立训练的模型。如果已有旧版导出缺少 manifest，重新运行第三方库 Notebook 即可生成。

## 独立性保证

- 增删 NumPy 模型不会影响原有 `source.models` 的模型发现机制。
- NumPy manifest 拥有独立的 `schema_version`，不会读取原有的 comparison manifest。
- NumPy 的依赖文件与运行目录均与原流程隔离。
- 手写 CatBoost JSON 导入器位于 `source/numpy_models`，并由第三方库参考 Notebook 调用验证。
