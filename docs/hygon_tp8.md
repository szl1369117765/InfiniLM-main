# 海光 TP8 源码和构建

主工程从本仓库 csrc、python 构建。对应算子位于相邻 InfiniCore-main 的 submodules/InfiniOps。请先构建 InfiniOps，再构建 InfiniLM，使用同一套头文件和动态库。提交时先在 InfiniOps 提交源码，再在 InfiniCore 提交子模块指针，最后同步 InfiniLM。

## 通信与图编译

在 InfiniLM 根目录执行 `bash scripts/build_hygon_tp8.bash "$BUILD_DIR"`，将四个可选库放入同一个独立构建目录。目标为 DTK 26.10、gfx936。用到的库需要在导入 _infinilm 前全局加载，通信库还需要在各 rank 开始推理前完成初始化。只允许一个本机八卡通信组使用专用缓冲区，设备按 0 到 7 排列。其他拓扑、未启用的通信路径和不支持的张量使用原有通信实现。

- DeepSeek V4 MTP 由 test/runtime/hygon/mtp 下的脚本选择 tp8.so 或 tp8_short.so。两者分别提供 ind03_ar 和带 FFN 标志的 ind03_peer，同一进程只加载其一。INFINILM_BUILD 指定包含 _infinilm、libinfiniops.so 和通信库的目录。
- Qwen 和 FM9G 共用 libq9collective.so。INFINI_Q9_FRESH_PREFILL=1 仅在主机上每个请求的 Q 和 KV 累积长度相等时复用偏移。INFINILM_TP8_FIXED_BATCHES=1 仅用于批次固定为 4、8、16 且最大批次为 16 的测试，默认保留完整批次。
- FM9G 通过 libfm9g.so 提供 BF16 专用内核。FM_SHORT_256=1 只用于单页图，FM_LONG=0 到 15 选择长序列模式，超过 8192 的输入走常规路径。FM_GEMM=1 启用适配形状的 GEMM。INFINILM_FM_SINGLE_LOAD=1 仅适用于设备权重独占且不再重载或导出的进程，默认关闭。
- examples/hygon/fm9g/direct 使用 FM_BUILD 指定统一构建目录。exact 是独立一致性实验，不能将其结果作为 direct 的正确性证明。

## Qwen 可选内核

在 InfiniOps 根目录运行 `python scripts/hygon/qwen/aot09.py "$AOT_DIR"` 生成三份头文件。为启用该路径，需在首次配置时将绝对目录加入所有相关 C++ 和设备编译单元的 include 路径。变更配置需重新编译相关单元。不提供生成头文件时使用通用实现。INFINI_Q9_MAX_SEQUENCE=8192 仅用于调度端已限制最大序列长度的进程。

## 验证说明

合并时在独立目录按已有 xmake 和 Ninja 编译参数重编译变更单元并链接。完整的模型输出、端到端性能和多次波动需要在统一构建下重新验证。
