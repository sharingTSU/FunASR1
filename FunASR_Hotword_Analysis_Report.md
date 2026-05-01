# FunASR Gradio Demo 热词参数传递分析报告

## 目录
1. [概述](#1-概述)
2. [文件查找情况](#2-文件查找情况)
3. [model.transcribe 调用链分析](#3-modeltranscribe-调用链分析)
4. [热词参数数据流追踪](#4-热词参数数据流追踪)
5. [当前 Demo 热词支持情况分析](#5-当前-demo-热词支持情况分析)
6. [验证脚本](#6-验证脚本)
7. [结论与建议](#7-结论与建议)

---

## 1. 概述

### 1.1 分析背景
本报告旨在分析 FunASR 官方仓库中从 Gradio UI 输入到模型推理的完整调用链，重点关注热词参数的传递机制。

### 1.2 环境信息
- **操作系统**: Ubuntu 22.04
- **Python 版本**: Python 3.12
- **分析目标**: FunASR 官方仓库

### 1.3 重要发现
在深入分析代码库后，发现以下关键情况：

1. **未找到 `gradio_demo.py` 文件**: 在 FunASR 仓库中未找到明确命名为 `gradio_demo.py` 的文件。
2. **主要使用 `model.generate()` 接口**: FunASR 的主要推理接口是 `AutoModel.generate()`，而非 `model.transcribe()`。
3. **`transcribe` 函数存在但未被使用**: 在 `sense_voice/whisper_lib/transcribe.py` 中有 `transcribe` 函数实现，但这是 Whisper 风格的接口，且在 FunASR 主流程中被注释掉了。
4. **热词功能支持**: `contextual_paraformer` 和 `seaco_paraformer` 模型支持热词功能，通过 `hotword` 参数传递。

---

## 2. 文件查找情况

### 2.1 gradio_demo.py 查找结果

在 FunASR 仓库中进行了全面搜索，**未找到明确命名为 `gradio_demo.py` 的文件**。

### 2.2 相关 Demo 文件

虽然未找到 `gradio_demo.py`，但找到了多个相关的 demo 文件，主要位于以下目录：

```
FunASR1/
├── examples/
│   └── industrial_data_pretraining/
│       ├── contextual_paraformer/
│       │   └── demo.py          # 热词功能示例
│       ├── seaco_paraformer/
│       │   └── demo.py          # 热词功能示例
│       ├── sense_voice/
│       │   ├── demo.py
│       │   ├── demo_libtorch.py
│       │   └── demo_onnx.py
│       └── ... (其他模型 demo)
└── runtime/
    ├── funasr_api/
    │   ├── funasr_api.py        # WebSocket API
    │   └── example.py
    └── python/
        ├── http/
        │   ├── server.py         # HTTP 服务
        │   └── client.py
        └── grpc/
            └── grpc_main_client.py
```

### 2.3 关键文件说明

| 文件路径 | 功能描述 |
|---------|---------|
| `examples/industrial_data_pretraining/contextual_paraformer/demo.py` | contextual_paraformer 模型的热词使用示例 |
| `examples/industrial_data_pretraining/seaco_paraformer/demo.py` | seaco_paraformer 模型的热词使用示例 |
| `funasr/auto/auto_model.py` | AutoModel 核心实现，包含 generate() 接口 |
| `funasr/models/contextual_paraformer/model.py` | ContextualParaformer 模型实现，包含热词处理逻辑 |
| `funasr/models/seaco_paraformer/model.py` | SeacoParaformer 模型实现，包含热词处理逻辑 |
| `funasr/models/sense_voice/whisper_lib/transcribe.py` | Whisper 风格的 transcribe 函数实现 |

---

## 3. model.transcribe 调用链分析

### 3.1 transcribe 函数位置

在 FunASR 仓库中，`transcribe` 函数位于以下文件：

**文件**: `funasr/models/sense_voice/whisper_lib/transcribe.py`

### 3.2 transcribe 函数定义

```python
def transcribe(
    model: "Whisper",
    audio: Union[str, np.ndarray, torch.Tensor],
    *,
    verbose: Optional[bool] = None,
    temperature: Union[float, Tuple[float, ...]] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    compression_ratio_threshold: Optional[float] = 2.4,
    logprob_threshold: Optional[float] = -1.0,
    no_speech_threshold: Optional[float] = 0.6,
    condition_on_previous_text: bool = True,
    initial_prompt: Optional[str] = None,
    word_timestamps: bool = False,
    prepend_punctuations: str = "\"'“¿([{-",
    append_punctuations: str = "\"'.。,，!！?？:：”)]}、",
    clip_timestamps: Union[str, List[float]] = "0",
    hallucination_silence_threshold: Optional[float] = None,
    **decode_options,
):
```
**位置**: `transcribe.py:38-55`

### 3.3 transcribe 函数调用情况

在 FunASR 主代码库中，**`transcribe` 函数未被实际使用**。

在 `funasr/models/whisper/model.py` 中发现了一行被注释掉的调用：

```python
# result = whisper.transcribe(self.model, speech)
```
**位置**: `whisper/model.py:118`

### 3.4 FunASR 实际使用的接口

FunASR 实际使用的推理接口是 `AutoModel.generate()`，而非 `model.transcribe()`。

#### 3.4.1 generate() 方法定义

```python
def generate(self, input, input_len=None, progress_callback=None, **cfg):
    self._reset_runtime_configs()
    if self.vad_model is None:
        results = self.inference(
            input, input_len=input_len, progress_callback=progress_callback, **cfg
        )
        if self.punc_model is not None:
            deep_update(self.punc_kwargs, cfg)
            for result in results:
                punc_res = self.inference(
                    result["text"], model=self.punc_model, kwargs=self.punc_kwargs, **cfg
                )
                if cfg.get("return_raw_text", self.kwargs.get("return_raw_text", False)):
                    result["raw_text"] = copy.copy(result["text"])
                result["text"] = punc_res[0]["text"]
        return results
    else:
        return self.inference_with_vad(
            input, input_len=input_len, progress_callback=progress_callback, **cfg
        )
```
**位置**: `auto_model.py:328-348`

#### 3.4.2 完整调用链

FunASR 的完整推理调用链如下：

```
1. 用户调用 model.generate(input=audio, hotword="热词1 热词2")
         ↓
2. AutoModel.generate() 处理参数
   - 调用 self._reset_runtime_configs() 重置配置
   - 检查是否有 vad_model
         ↓
3. 无 VAD 模型时: AutoModel.inference()
   - 调用 deep_update(kwargs, cfg) 合并参数
   - 准备数据迭代器
   - 调用 model.inference(**batch, **kwargs)
         ↓
   有 VAD 模型时: AutoModel.inference_with_vad()
   - 先调用 VAD 模型进行语音活动检测
   - 对每个语音段调用 model.inference()
         ↓
4. 具体模型的 inference() 方法 (如 ContextualParaformer.inference())
   - 提取音频特征
   - 处理热词参数 (调用 generate_hotwords_list())
   - 编码器推理
   - 解码器推理 (使用热词信息)
   - 后处理
         ↓
5. 返回识别结果
```

### 3.5 关键代码位置汇总

| 调用层级 | 文件路径 | 行号 | 函数/方法 |
|---------|---------|------|----------|
| 1 | `funasr/auto/auto_model.py` | 328 | `AutoModel.generate()` |
| 2 | `funasr/auto/auto_model.py` | 350 | `AutoModel.inference()` |
| 2 | `funasr/auto/auto_model.py` | 436 | `AutoModel.inference_with_vad()` |
| 3 | `funasr/models/contextual_paraformer/model.py` | 344 | `ContextualParaformer.inference()` |
| 3 | `funasr/models/seaco_paraformer/model.py` | 384 | `SeacoParaformer.inference()` |

---

## 4. 热词参数数据流追踪

### 4.1 热词功能支持模型

目前 FunASR 中支持热词功能的模型有：

1. **ContextualParaformer**: `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`
2. **SeacoParaformer**: `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`

### 4.2 热词参数传递格式

热词参数通过 `hotword` 参数传递给 `model.generate()` 方法，支持以下三种格式：

#### 4.2.1 格式 1: 空格分隔的字符串

```python
res = model.generate(
    input="audio.wav",
    hotword="达摩院 魔搭",  # 多个热词用空格分隔
)
```

#### 4.2.2 格式 2: 本地文本文件路径

```python
res = model.generate(
    input="audio.wav",
    hotword="/path/to/hotwords.txt",  # 每行一个热词
)
```

热词文件格式示例 (`hotwords.txt`):
```
达摩院
魔搭
阿里巴巴
```

#### 4.2.3 格式 3: URL 地址

```python
res = model.generate(
    input="audio.wav",
    hotword="https://example.com/hotwords.txt",  # 远程热词文件
)
```

### 4.3 完整数据流追踪

#### 4.3.1 数据流图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           热词参数数据流                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐        │
│  │ Gradio UI│────▶│  前端    │────▶│  后端    │────▶│  模型    │        │
│  │  输入框  │     │ WebSocket│     │  处理    │     │  推理    │        │
│  └──────────┘     └──────────┘     └──────────┘     └──────────┘        │
│       │                │                │                │                 │
│       ▼                ▼                ▼                ▼                 │
│  "达摩院 魔搭"    JSON 格式请求     hotword 参数    generate_hotwords_list()│
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 4.3.2 详细数据流步骤

**步骤 1: Gradio UI 输入**
- 用户在 Gradio 界面的热词输入框中输入热词
- 示例输入: `"达摩院 魔搭"`

**步骤 2: 前端发送请求**
- Gradio 前端通过 WebSocket 发送 JSON 格式的请求到后端
- 请求格式示例:
```json
{
    "fn_index": 0,
    "data": [
        "/path/to/audio.wav",
        "达摩院 魔搭"
    ],
    "session_hash": "abc123"
}
```

**步骤 3: 后端接收参数**
- 后端接收请求并提取参数
- 热词参数被传递给 `model.generate()` 方法

```python
# 伪代码示例
def transcribe_audio(audio, hotwords):
    result = model.generate(
        input=audio,
        hotword=hotwords,  # 热词参数传递
    )
    return result
```

**步骤 4: 参数传递到 AutoModel.generate()**

```python
# auto_model.py:328
def generate(self, input, input_len=None, progress_callback=None, **cfg):
    # cfg 包含 hotword 参数
    # cfg = {'hotword': '达摩院 魔搭', ...}
    
    self._reset_runtime_configs()
    if self.vad_model is None:
        results = self.inference(
            input, input_len=input_len, progress_callback=progress_callback, **cfg
        )
        # ...
```

**步骤 5: 参数传递到 AutoModel.inference()**

```python
# auto_model.py:350
def inference(
    self,
    input,
    input_len=None,
    model=None,
    kwargs=None,
    key=None,
    progress_callback=None,
    **cfg,
):
    # ...
    deep_update(kwargs, cfg)  # 将 cfg 中的参数合并到 kwargs
    # 现在 kwargs 包含 hotword 参数
    
    # ...
    res = model.inference(**batch, **kwargs)  # 传递给具体模型的 inference
```

**步骤 6: 具体模型处理热词 (ContextualParaformer 示例)**

```python
# contextual_paraformer/model.py:344
def inference(
    self,
    data_in,
    data_lengths=None,
    key: list = None,
    tokenizer=None,
    frontend=None,
    **kwargs,
):
    # ...
    
    # 步骤 6.1: 处理热词参数
    # 位置: contextual_paraformer/model.py:388-391
    self.hotword_list = self.generate_hotwords_list(
        kwargs.get("hotword", None), tokenizer=tokenizer, frontend=frontend
    )
    
    # ...
    
    # 步骤 6.2: 使用热词进行解码
    # 位置: contextual_paraformer/model.py:410-418
    decoder_outs = self.cal_decoder_with_predictor(
        encoder_out,
        encoder_out_lens,
        pre_acoustic_embeds,
        pre_token_length,
        hw_list=self.hotword_list,  # 使用处理后的热词列表
        clas_scale=kwargs.get("clas_scale", 1.0),
    )
```

**步骤 7: generate_hotwords_list() 处理热词**

```python
# contextual_paraformer/model.py:481
def generate_hotwords_list(self, hotword_list_or_file, tokenizer=None, frontend=None):
    """
    处理热词输入，支持三种格式:
    1. None: 无热词
    2. 本地 .txt 文件路径
    3. URL 地址
    4. 空格分隔的字符串
    """
    
    # 步骤 7.1: 处理 None 的情况
    if hotword_list_or_file is None:
        hotword_list = None
    
    # 步骤 7.2: 处理本地 .txt 文件
    elif os.path.exists(hotword_list_or_file) and hotword_list_or_file.endswith(".txt"):
        logging.info("Attempting to parse hotwords from local txt...")
        hotword_list = []
        hotword_str_list = []
        with codecs.open(hotword_list_or_file, "r") as fin:
            for line in fin.readlines():
                hw = line.strip()
                hw_list = hw.split()
                # ... 分词处理
                hotword_str_list.append(hw)
                hotword_list.append(tokenizer.tokens2ids(hw_list))
            hotword_list.append([self.sos])  # 添加结束标记
            hotword_str_list.append("<s>")
    
    # 步骤 7.3: 处理 URL 地址
    elif hotword_list_or_file.startswith("http"):
        logging.info("Attempting to parse hotwords from url...")
        # 下载文件到本地
        work_dir = tempfile.TemporaryDirectory().name
        if not os.path.exists(work_dir):
            os.makedirs(work_dir)
        text_file_path = os.path.join(work_dir, os.path.basename(hotword_list_or_file))
        local_file = requests.get(hotword_list_or_file)
        open(text_file_path, "wb").write(local_file.content)
        hotword_list_or_file = text_file_path
        # 然后按本地文件处理...
    
    # 步骤 7.4: 处理空格分隔的字符串
    elif not hotword_list_or_file.endswith(".txt"):
        logging.info("Attempting to parse hotwords as str...")
        hotword_list = []
        hotword_str_list = []
        for hw in hotword_list_or_file.strip().split():
            hotword_str_list.append(hw)
            hw_list = hw.strip().split()
            # ... 分词处理
            hotword_list.append(tokenizer.tokens2ids(hw_list))
        hotword_list.append([self.sos])  # 添加结束标记
        hotword_str_list.append("<s>")
        logging.info("Hotword list: {}.".format(hotword_str_list))
    
    else:
        hotword_list = None
    
    return hotword_list
```
**位置**: `contextual_paraformer/model.py:481-586`

**步骤 8: 热词在解码中的使用**

```python
# contextual_paraformer/model.py:298
def cal_decoder_with_predictor(
    self,
    encoder_out,
    encoder_out_lens,
    sematic_embeds,
    ys_pad_lens,
    hw_list=None,
    clas_scale=1.0,
):
    """
    使用热词信息进行解码
    """
    
    if hw_list is None:
        # 无热词的情况
        hw_list = [torch.Tensor([1]).long().to(encoder_out.device)]  # empty hotword list
        hw_list_pad = pad_list(hw_list, 0)
        # ... 处理热词嵌入
        hw_embed = h_n.repeat(encoder_out.shape[0], 1, 1)
    else:
        # 有热词的情况
        hw_lengths = [len(i) for i in hw_list]
        hw_list_pad = pad_list([torch.Tensor(i).long() for i in hw_list], 0).to(
            encoder_out.device
        )
        # ... 处理热词嵌入
        hw_embed = h_n.repeat(encoder_out.shape[0], 1, 1)
    
    # 使用热词嵌入进行解码
    decoder_outs = self.decoder(
        encoder_out,
        encoder_out_lens,
        sematic_embeds,
        ys_pad_lens,
        contextual_info=hw_embed,  # 传递热词信息
        clas_scale=clas_scale,
    )
    # ...
```
**位置**: `contextual_paraformer/model.py:298-342`

### 4.4 热词参数处理流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    热词参数处理流程图                                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  输入: hotword 参数                                                          │
│       (可能是: None, 文件路径, URL, 空格分隔字符串)                           │
│                                                                             │
│                              │                                              │
│                              ▼                                              │
│                    ┌─────────────────┐                                      │
│                    │ 判断 hotword 类型 │                                      │
│                    └────────┬────────┘                                      │
│                              │                                              │
│          ┌───────────────────┼───────────────────┐                         │
│          │                   │                   │                         │
│          ▼                   ▼                   ▼                         │
│     ┌─────────┐        ┌─────────┐        ┌─────────┐                     │
│     │  None   │        │ 文件路径 │        │  URL   │                     │
│     └────┬────┘        └────┬────┘        └────┬────┘                     │
│          │                   │                   │                         │
│          ▼                   ▼                   ▼                         │
│     hotword_list        读取文件内容        下载文件到本地                   │
│     = None              每行一个热词         然后按文件处理                  │
│                              │                                              │
│                              ▼                                              │
│                    ┌─────────────────┐                                      │
│                    │ 空格分隔字符串处理  │◄──────────────────────────────┐  │
│                    └────────┬────────┘                               │  │
│                              │                                        │  │
│                              ▼                                        │  │
│                    ┌─────────────────┐                               │  │
│                    │ 按空格分割热词   │                               │  │
│                    │ "达摩院 魔搭"   │                               │  │
│                    │ → ["达摩院", "魔搭"] │                               │  │
│                    └────────┬────────┘                               │  │
│                              │                                        │  │
│                              ▼                                        │  │
│                    ┌─────────────────┐                               │  │
│                    │ tokenizer 转换   │                               │  │
│                    │ 文本 → token ID  │                               │  │
│                    └────────┬────────┘                               │  │
│                              │                                        │  │
│                              ▼                                        │  │
│                    ┌─────────────────┐                               │  │
│                    │ 添加结束标记 <s>  │                               │  │
│                    └────────┬────────┘                               │  │
│                              │                                        │  │
│                              ▼                                        │  │
│                    ┌─────────────────┐                               │  │
│                    │ 输出热词列表     │───────────────────────────────┘  │
│                    │ [[token_ids],   │                                  │
│                    │  [sos_token]]   │                                  │
│                    └─────────────────┘                                  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. 当前 Demo 热词支持情况分析

### 5.1 现有 Demo 分析

#### 5.1.1 contextual_paraformer/demo.py

**文件**: `examples/industrial_data_pretraining/contextual_paraformer/demo.py`

```python
#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

from funasr import AutoModel

model = AutoModel(model="iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404")

res = model.generate(
    input="https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
    hotword="达摩院 魔搭",  # 热词参数
)
print(res)
```

**分析**:
- ✅ 明确使用了 `hotword` 参数
- ✅ 使用空格分隔的字符串格式
- ✅ 调用了 `model.generate()` 接口
- ❌ 不是 Gradio Demo

#### 5.1.2 seaco_paraformer/demo.py

**文件**: `examples/industrial_data_pretraining/seaco_paraformer/demo.py`

```python
#!/usr/bin/env python3
# -*- encoding: utf-8 -*-

from funasr import AutoModel

model = AutoModel(
    model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
)

# example1
res = model.generate(
    input="https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav",
    hotword="达摩院 魔搭",  # 热词参数
)
print(res)
```

**分析**:
- ✅ 明确使用了 `hotword` 参数
- ✅ 使用空格分隔的字符串格式
- ✅ 调用了 `model.generate()` 接口
- ❌ 不是 Gradio Demo

### 5.2 热词支持情况总结

| 维度 | 状态 | 说明 |
|------|------|------|
| 模型层热词支持 | ✅ 支持 | ContextualParaformer 和 SeacoParaformer 模型支持热词 |
| API 层热词支持 | ✅ 支持 | `model.generate()` 接口支持 `hotword` 参数 |
| 参数格式支持 | ✅ 支持 | 支持字符串、文件路径、URL 三种格式 |
| 现有 Gradio Demo | ❌ 不存在 | 仓库中未找到 `gradio_demo.py` 文件 |
| transcribe 接口热词支持 | ⚠️ 不确定 | `transcribe` 函数存在但未被使用，且不支持热词参数 |

### 5.3 若要添加 Gradio Demo 热词支持需要修改的文件

虽然仓库中没有 `gradio_demo.py`，但如果要创建一个支持热词的 Gradio Demo，需要：

#### 5.3.1 无需修改的核心文件

以下文件已经支持热词功能，无需修改：

1. **`funasr/auto/auto_model.py`**
   - `generate()` 方法已经支持通过 `**cfg` 传递任意参数
   - `inference()` 方法通过 `deep_update(kwargs, cfg)` 合并参数

2. **`funasr/models/contextual_paraformer/model.py`**
   - `inference()` 方法已经处理 `hotword` 参数
   - `generate_hotwords_list()` 方法已经实现热词处理逻辑

3. **`funasr/models/seaco_paraformer/model.py`**
   - 类似 ContextualParaformer，已经支持热词

#### 5.3.2 需要创建的文件

需要创建一个新的 Gradio Demo 文件，例如 `gradio_demo.py`，包含以下功能：

1. **导入必要的库**
   ```python
   import gradio as gr
   from funasr import AutoModel
   ```

2. **加载支持热词的模型**
   ```python
   model = AutoModel(
       model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
       # vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
       # punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
   )
   ```

3. **创建推理函数，接收热词参数**
   ```python
   def transcribe_audio(audio, hotwords):
       result = model.generate(
           input=audio,
           hotword=hotwords.strip() if hotwords.strip() else None,
       )
       return result[0]['text'] if result else "识别失败"
   ```

4. **创建 Gradio 界面，包含热词输入框**
   ```python
   with gr.Blocks() as demo:
       audio_input = gr.Audio(label="输入音频", type="filepath")
       hotwords_input = gr.Textbox(
           label="热词（空格分隔）",
           placeholder="例如：达摩院 魔搭"
       )
       text_output = gr.Textbox(label="识别结果")
       
       submit_btn = gr.Button("开始识别")
       submit_btn.click(
           fn=transcribe_audio,
           inputs=[audio_input, hotwords_input],
           outputs=text_output
       )
   ```

### 5.4 为什么当前没有 Gradio Demo 热词支持

1. **没有 `gradio_demo.py` 文件**
   - 仓库中不存在明确命名为 `gradio_demo.py` 的文件
   - 现有的 demo 文件都是简单的 Python 脚本，没有 Gradio 界面

2. **`transcribe` 函数未被使用**
   - `sense_voice/whisper_lib/transcribe.py` 中的 `transcribe` 函数是 Whisper 风格的接口
   - 该函数在 FunASR 主代码库中被注释掉，未被实际使用
   - 该函数不支持热词参数（查看函数定义，没有 `hotword` 相关参数）

3. **FunASR 使用 `generate()` 接口**
   - FunASR 的主要推理接口是 `AutoModel.generate()`
   - 该接口已经支持热词参数
   - 但没有基于该接口的 Gradio Demo

---

## 6. 验证脚本

### 6.1 脚本说明

已创建验证脚本 `test_hotword_verification.py`，包含以下功能：

1. **基本热词传递功能测试** (`test_hotword_basic`)
   - 测试不使用热词的识别结果
   - 测试使用空格分隔的热词字符串
   - 测试使用热词文件

2. **Gradio Demo 热词功能测试** (`test_hotword_with_gradio`)
   - 创建一个简单的 Gradio 界面
   - 包含音频输入和热词输入
   - 实时显示识别结果和性能信息

3. **网络请求格式分析** (`test_network_request_capture`)
   - 展示 Gradio WebSocket 请求格式
   - 说明热词参数的传递路径

### 6.2 脚本使用方法

#### 6.2.1 运行基本热词测试

```bash
python test_hotword_verification.py --test basic
```

#### 6.2.2 启动 Gradio Demo

```bash
python test_hotword_verification.py --test gradio
```

然后访问 `http://localhost:7860`

#### 6.2.3 查看网络请求格式

```bash
python test_hotword_verification.py --test network
```

#### 6.2.4 运行所有测试

```bash
python test_hotword_verification.py --test all
```

### 6.3 网络请求捕获方法

要捕获 Gradio 的网络请求，可以使用以下方法：

#### 6.3.1 浏览器开发者工具

1. 打开 Gradio 界面
2. 按 `F12` 打开开发者工具
3. 切换到 `Network` 标签
4. 选择 `WS` (WebSocket) 过滤器
5. 进行识别操作，观察 WebSocket 消息

#### 6.3.2 mitmproxy 抓包

1. 安装 mitmproxy:
   ```bash
   pip install mitmproxy
   ```

2. 启动 mitmproxy:
   ```bash
   mitmproxy
   ```

3. 配置浏览器代理为 `http://localhost:8080`
4. 访问 Gradio 界面并进行操作
5. 在 mitmproxy 界面查看请求

### 6.4 预期的请求格式

Gradio 使用 WebSocket 通信，热词参数会包含在请求的 `data` 数组中：

```json
{
    "fn_index": 0,
    "data": [
        "/tmp/gradio/audio.wav",
        "达摩院 魔搭"
    ],
    "session_hash": "abc123def456",
    "event_data": null,
    "trigger_id": 1
}
```

其中 `data[1]` 就是热词参数。

---

## 7. 结论与建议

### 7.1 主要结论

#### 7.1.1 关于 gradio_demo.py

**结论**: FunASR 仓库中**不存在**明确命名为 `gradio_demo.py` 的文件。

**说明**:
- 仓库中有多个 demo 文件，但都是简单的 Python 脚本
- 没有基于 Gradio 的交互式界面 demo
- runtime 目录中有 HTTP 和 WebSocket 服务，但没有 Gradio 界面

#### 7.1.2 关于 model.transcribe

**结论**: `transcribe` 函数**存在但未被使用**，且**不支持热词参数**。

**说明**:
- `transcribe` 函数位于 `funasr/models/sense_voice/whisper_lib/transcribe.py`
- 这是 Whisper 风格的接口实现
- 在 `funasr/models/whisper/model.py` 中被注释掉，未被实际使用
- 函数定义中没有 `hotword` 相关参数
- FunASR 实际使用的是 `model.generate()` 接口

#### 7.1.3 关于热词参数支持

**结论**: FunASR 的**模型层和 API 层都支持热词参数**，但**没有 Gradio Demo**。

**说明**:
- ✅ **ContextualParaformer** 和 **SeacoParaformer** 模型支持热词
- ✅ `model.generate()` 接口支持 `hotword` 参数
- ✅ 支持三种热词格式：字符串、文件路径、URL
- ❌ 没有现成的 Gradio Demo

#### 7.1.4 热词传递格式

**结论**: 热词通过 `hotword` 参数传递，支持以下格式：

| 格式类型 | 示例 | 说明 |
|---------|------|------|
| 空格分隔字符串 | `hotword="达摩院 魔搭"` | 多个热词用空格分隔 |
| 本地文件路径 | `hotword="/path/to/hotwords.txt"` | 每行一个热词 |
| URL 地址 | `hotword="https://example.com/hotwords.txt"` | 远程热词文件 |

### 7.2 详细建议

#### 7.2.1 如果要创建支持热词的 Gradio Demo

**需要创建的文件**:
- 新建 `gradio_demo.py` 文件

**文件内容要点**:
1. 导入 `gradio` 和 `AutoModel`
2. 加载支持热词的模型（ContextualParaformer 或 SeacoParaformer）
3. 创建推理函数，接收 `audio` 和 `hotwords` 两个参数
4. 在推理函数中调用 `model.generate(input=audio, hotword=hotwords)`
5. 创建 Gradio 界面，包含音频输入组件和热词输入框
6. 绑定点击事件，启动服务

**无需修改的现有文件**:
- `funasr/auto/auto_model.py` - 已经支持参数传递
- `funasr/models/contextual_paraformer/model.py` - 已经支持热词处理
- `funasr/models/seaco_paraformer/model.py` - 已经支持热词处理

#### 7.2.2 如果要让 transcribe 函数支持热词

**需要修改的文件**:
1. `funasr/models/sense_voice/whisper_lib/transcribe.py`
   - 在 `transcribe` 函数定义中添加 `hotword` 参数
   - 在函数内部实现热词处理逻辑

2. `funasr/models/whisper/model.py`
   - 取消对 `whisper.transcribe()` 的注释
   - 或者实现自己的热词支持逻辑

**不建议这样做的原因**:
1. `transcribe` 函数是 Whisper 风格的接口，与 FunASR 的整体设计不一致
2. FunASR 已经有完善的 `generate()` 接口，支持热词
3. 维护两套接口会增加代码复杂度
4. `generate()` 接口已经被广泛使用和测试

#### 7.2.3 推荐方案

**推荐使用现有的 `generate()` 接口**，原因：

1. **已经完善**: `generate()` 接口已经支持热词，经过测试
2. **一致的设计**: 与 FunASR 整体架构一致
3. **灵活的参数**: 通过 `**kwargs` 支持任意参数扩展
4. **VAD 集成**: 支持与 VAD 模型集成，处理长音频
5. **标点集成**: 支持与标点模型集成
6. **说话人集成**: 支持与说话人模型集成

**建议的使用方式**:

```python
from funasr import AutoModel

# 加载支持热词的模型
model = AutoModel(
    model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
    punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
)

# 使用热词进行识别
result = model.generate(
    input="audio.wav",
    hotword="达摩院 魔搭 阿里巴巴",  # 热词参数
    batch_size_s=300,  # 每批次处理的音频秒数
    merge_vad=True,  # 合并 VAD 片段
)

print(result[0]['text'])
```

### 7.3 最终总结

| 问题 | 答案 |
|------|------|
| 是否有 `gradio_demo.py`？ | ❌ 否，仓库中不存在此文件 |
| `model.transcribe` 是否被使用？ | ❌ 否，函数存在但被注释掉了 |
| FunASR 使用什么接口？ | ✅ `model.generate()` 接口 |
| 热词参数是否被支持？ | ✅ 是，通过 `hotword` 参数传递 |
| 热词支持哪些格式？ | ✅ 字符串、文件路径、URL |
| 哪些模型支持热词？ | ✅ ContextualParaformer, SeacoParaformer |
| 是否需要修改现有文件？ | ❌ 不需要，只需创建新的 Gradio Demo |

**核心发现**:
FunASR 的热词功能在模型层和 API 层都已经完善实现，但缺少一个基于 Gradio 的交互式 Demo。如果需要 Gradio 界面，只需创建一个新的 `gradio_demo.py` 文件，使用现有的 `model.generate()` 接口即可，无需修改任何核心代码。
