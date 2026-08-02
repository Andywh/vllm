# 架构概览

本文档概述 vLLM 的整体架构。

> 本文为 [arch_overview.md](arch_overview.md) 的中文翻译，便于阅读；以英文原文为准。

[TOC]

## 入口（Entrypoints）

vLLM 提供多种与系统交互的入口。下图展示它们之间的关系。

![入口关系图](../assets/design/arch_overview/entrypoints.excalidraw.png)

### LLM 类

`LLM` 类是做**离线推理**（offline inference）的主要 Python 接口——即在不启动独立推理服务的情况下，直接与模型交互。

以下是 `LLM` 类的使用示例：

??? code

    ```python
    from vllm import LLM, SamplingParams

    # 定义输入 prompt 列表
    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "The largest ocean is",
    ]

    # 定义采样参数
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    # 使用 OPT-125M 模型初始化 LLM 引擎
    llm = LLM(model="facebook/opt-125m")

    # 为输入 prompt 生成输出
    outputs = llm.generate(prompts, sampling_params)

    # 打印生成结果
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    ```

更多 API 细节见 API 文档中的 [离线推理](../api/README.md#offline-inference) 章节。

`LLM` 类的代码位于 [vllm/entrypoints/llm.py](../../vllm/entrypoints/llm.py)。

### 在线 Serving

vLLM 的第二个主要接口是在线服务。可通过 `vllm serve` 命令启动：

```bash
vllm serve <model>
```

`vllm` CLI 的代码位于 [vllm/entrypoints/cli/main.py](../../vllm/entrypoints/cli/main.py)。

有时你会看到 API Server 入口被直接调用，而不是通过 `vllm` CLI。例如：

```bash
python -m vllm.entrypoints.openai.api_server --model <model>
```

!!! warning

    `python -m vllm.entrypoints.openai.api_server` 已弃用，未来版本可能不再支持。

该代码位于 [vllm/entrypoints/openai/api_server.py](../../vllm/entrypoints/openai/api_server.py)。

API Server 的更多细节见 [在线 Serving](../serving/online_serving/README.md) 文档。

## V1 进程架构

vLLM V1 采用多进程架构，以分离职责并最大化吞吐。理解该架构对正确规划部署时的 CPU 资源很重要。关键进程如下：

### API Server 进程

API Server 进程负责处理 HTTP 请求（如 OpenAI 兼容 API）、输入预处理（分词、多模态数据加载），并将结果流式返回给客户端。它通过 ZMQ socket 与 Engine Core 进程通信。

默认有 **1 个 API Server 进程**；启用数据并行时，API Server 数量会自动扩展以匹配 data parallel 规模，也可通过 `--api-server-count` 手动配置。每个 API Server 通过 ZMQ 以多对多拓扑连接到**所有** Engine Core，使任意 API Server 都能将请求路由到任意 Engine Core。每个 API Server 进程会使用多个 CPU 线程加载媒体数据（由 `VLLM_MEDIA_LOADING_THREAD_COUNT` 控制，默认 8）。

代码位于 [vllm/entrypoints/openai/api_server.py](../../vllm/entrypoints/openai/api_server.py) 和 [vllm/v1/utils.py](../../vllm/v1/utils.py)。

### Engine Core 进程

Engine Core 进程运行调度器、管理 KV cache，并协调 GPU Worker 上的模型执行。它运行一个 busy loop，持续调度请求并将工作分发给 GPU Worker。

每个 data parallel rank 有 **1 个 Engine Core 进程**。例如 `--data-parallel-size 4` 时，有 4 个 Engine Core 进程。

代码位于 [vllm/v1/engine/core.py](../../vllm/v1/engine/core.py) 和 [vllm/v1/engine/utils.py](../../vllm/v1/engine/utils.py)。

### GPU Worker 进程

每个 GPU 由独立的 Worker 进程管理。Worker 加载模型权重、执行 forward、管理 GPU 内存，并与所属的 Engine Core 通信。

每个 GPU 有 **1 个 Worker 进程**。每个 Engine Core 下的 GPU Worker 总数 = `tensor_parallel_size × pipeline_parallel_size`。

代码位于 [vllm/v1/executor/multiproc_executor.py](../../vllm/v1/executor/multiproc_executor.py) 和 [vllm/v1/worker/gpu_worker.py](../../vllm/v1/worker/gpu_worker.py)。

### DP Coordinator 进程（条件性）

使用数据并行（`--data-parallel-size > 1`）时，会额外有一个协调进程，负责 DP rank 间的负载均衡，以及 MoE 模型的同步 forward。

启用数据并行时有 **1 个 DP Coordinator 进程**。

代码位于 [vllm/v1/engine/coordinator.py](../../vllm/v1/engine/coordinator.py)。

### 进程数量汇总

对于拥有 `N` 个 GPU、`TP` 张量并行规模、`DP` 数据并行规模、`A` 个 API Server 的部署：

| 进程类型 | 数量 | 说明 |
| - | - | - |
| API Server | `A`（默认 `DP`） | 处理 HTTP 请求与输入预处理 |
| Engine Core | `DP`（默认 1） | 调度器与 KV cache 管理 |
| GPU Worker | `N`（= `DP × PP × TP`） | 每个 GPU 一个，执行模型 forward |
| DP Coordinator | `DP > 1` 时为 1，否则 0 | DP rank 间负载均衡 |
| **合计** | **`A + DP + N`（`DP > 1` 时 +1）** | |

例如，典型的 4 GPU 单节点部署（`vllm serve -tp=4`）：

- 1 个 API Server + 1 个 Engine Core + 4 个 GPU Worker = **6 个进程**

<figure markdown="1">
![V1 进程架构 - TP=4](../assets/design/arch_overview/v1_process_architecture_tp4.png)
</figure>

8 GPU 数据并行部署（`vllm serve -tp=2 -dp=4`）：

- 4 个 API Server + 4 个 Engine Core + 8 个 GPU Worker + 1 个 DP Coordinator = **17 个进程**

<figure markdown="1">
![V1 进程架构 - TP=2, DP=4](../assets/design/arch_overview/v1_process_architecture_tp2_dp4.png)
</figure>

CPU 资源规划建议见 [GPU 部署的 CPU 资源](../configuration/optimization.md#cpu-resources-for-gpu-deployments)。

## LLM Engine

`LLMEngine` 和 `AsyncLLMEngine` 是 vLLM 系统的核心，负责模型推理与异步请求处理。

![LLMEngine 关系图](../assets/design/arch_overview/llm_engine.excalidraw.png)

### LLMEngine

`LLMEngine` 是 vLLM 引擎的核心组件，负责接收客户端请求并生成模型输出，包括：

- **输入处理**：使用指定 tokenizer 对输入文本分词。
- **调度**：决定每一步处理哪些请求。
- **模型执行**：管理语言模型执行，包括跨多 GPU 的分布式执行。
- **输出处理**：处理模型输出，将 token ID 解码为人类可读文本。

`LLMEngine` 代码位于 [vllm/engine/llm_engine.py](../../vllm/engine/llm_engine.py)。

!!! note

    当前默认引擎已迁移到 V1，实际实现主要在 `vllm/v1/engine/`。

### AsyncLLMEngine

`AsyncLLMEngine` 是 `LLMEngine` 的异步封装，使用 `asyncio` 创建后台循环持续处理请求，适用于在线 serving——可处理多个并发请求并向客户端流式输出。

OpenAI 兼容 API Server 使用 `AsyncLLMEngine`。还有一个更简单的 demo API Server：[examples/applications/api_server/server.py](../../examples/applications/api_server/server.py)。

`AsyncLLMEngine` 代码位于 [vllm/engine/async_llm_engine.py](../../vllm/engine/async_llm_engine.py)。

## Worker

Worker 是执行模型推理的进程。vLLM 遵循常见做法：**一个进程控制一个加速器设备**（如 GPU）。

例如，张量并行规模为 2、流水线并行规模为 2 时，共有 4 个 Worker。Worker 通过 `rank` 和 `local_rank` 标识：`rank` 用于全局编排，`local_rank` 主要用于分配加速器设备及访问本地资源（文件系统、共享内存等）。

## Model Runner

每个 Worker 有一个 Model Runner 对象，负责加载和运行模型。大量模型执行逻辑在此，例如准备输入 tensor、捕获 cudagraph 等。

## Model

每个 Model Runner 有一个 Model 对象，即实际的 `torch.nn.Module` 实例。各类配置如何影响最终得到的模型类，见 [Hugging Face 集成](huggingface_integration.md)。

## 类层次结构

下图展示 vLLM 的类层次：

![类层次结构](../assets/design/hierarchy.png)

该层次结构背后有几个重要设计选择：

1\. **可扩展性（Extensibility）**：层次中所有类都接受一个包含全部必要信息的配置对象。[VllmConfig](https://github.com/vllm-project/vllm/blob/d1c6799b8870e513bf4f2305cbf6cda9fc3d773b/vllm/config.py#L2036) 是主要传递的配置对象。类层次较深，每个类都需要读取自己关心的配置。把所有配置封装在一个对象里，可以方便传递并访问所需字段。假设要新增一个只影响 Model Runner 的功能（LLM 推理领域变化很快，这很常见），只需在 `VllmConfig` 中增加配置项；由于传递的是完整 config 对象，Model Runner 可直接访问，无需修改 Engine、Worker 或 Model 的构造函数。

2\. **统一性（Uniformity）**：Model Runner 需要统一接口来创建和初始化模型。vLLM 支持 50 多种主流开源模型，每种初始化逻辑不同。若构造函数签名因模型而异，Model Runner 就需要复杂且易错的反射逻辑才能正确调用。通过统一模型类构造函数，Model Runner 无需知道具体模型类型即可创建和初始化。这对组合模型也很有用——视觉-语言模型通常由视觉模型和语言模型组成，统一构造函数后，可分别创建再组合。

!!! note
    为支持这一变化，所有 vLLM 模型的构造函数签名已更新为：

    ```python
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
    ```

    为避免误传参数，构造函数现为**仅关键字参数**。若传入旧配置会报错。vLLM 内部模型已全部更新；树外注册模型需自行适配，例如用 shim 将旧签名映射到新签名：

    ??? code

        ```python
        class MyOldModel(nn.Module):
            def __init__(
                self,
                config,
                cache_config: Optional[CacheConfig] = None,
                quant_config: Optional[QuantizationConfig] = None,
                lora_config: Optional[LoRAConfig] = None,
                prefix: str = "",
            ) -> None:
                ...

        from vllm.config import VllmConfig
        class MyNewModel(MyOldModel):
            def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
                config = vllm_config.model_config.hf_config
                cache_config = vllm_config.cache_config
                quant_config = vllm_config.quant_config
                lora_config = vllm_config.lora_config
                super().__init__(config, cache_config, quant_config, lora_config, prefix)

        from packaging import version
        if version.parse(__version__) >= version.parse("0.6.4"):
            MyModel = MyNewModel
        else:
            MyModel = MyOldModel
        ```

    这样模型可同时兼容新旧 vLLM 版本。

3\. **初始化时做分片与量化（Sharding and Quantization at Initialization）**：某些功能需要改变模型权重，例如张量并行要分片权重，量化要量化权重。有两种实现方式：初始化**之后**改权重，或初始化**期间**改权重。vLLM 选择后者。第一种方式对超大模型不可扩展。例如用 16 张 H100 80GB 跑 405B 模型（约 810GB 权重），理想情况下每张 GPU 只加载约 50GB。若在初始化后再分片，每张 GPU 需先加载完整 810GB 再分片，内存开销巨大。若在初始化时分片，每一层只创建所需分片，内存开销小得多。量化同理。注意模型构造函数还增加了 `prefix` 参数，使模型可根据 prefix 差异化初始化，用于非均匀量化（模型不同部分采用不同量化策略）。顶层模型通常 `prefix=""`，子模型如 `"vision"` 或 `"language"`，一般与 checkpoint 中该 module 的 state dict 名称一致。

该设计的一个缺点是：难以对 vLLM 单个组件写单元测试，因为每个组件都需要完整 config 初始化。解决方案是提供默认初始化函数，创建所有字段为 `None` 的默认 config；若组件只关心少数字段，可创建默认 config 并设置相关字段，从而隔离测试。注意 vLLM 中许多测试是端到端测试，因此影响有限。

总之，完整的配置对象 `VllmConfig` 可视为 Engine 级别的全局状态，在所有 vLLM 类之间共享。
